#!/usr/bin/env python3
"""Build a curated raw-audio review set from EnvironmentalCNN predictions."""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file and return its rows as dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Load the dataset manifest and index records by their unique record ID."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Dataset manifest does not contain a records list.")
    return {
        str(record["record_id"]): record
        for record in records
        if isinstance(record, dict) and record.get("record_id")
    }


def resolve_audio_path(raw_path: str, audio_root: Path | None, dataset: str) -> Path:
    """Resolve an original audio path, optionally using a local dataset root."""
    original = Path(raw_path)
    if original.is_file():
        return original
    if audio_root is not None:
        candidates = [
            audio_root / dataset / original.name,
            audio_root / original.name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return original


def select_pair_samples(
    errors: list[dict[str, str]],
    samples_per_pair: int,
    pair_limit: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    """Select balanced high-confidence and near-boundary errors per confusion pair."""
    pair_counts = Counter(
        (row["true_label"], row["predicted_label"]) for row in errors
    )
    selected: list[dict[str, str]] = []
    used_ids: set[str] = set()

    for true_label, predicted_label in [
        pair for pair, _ in pair_counts.most_common(pair_limit)
    ]:
        candidates = [
            row for row in errors
            if row["true_label"] == true_label
            and row["predicted_label"] == predicted_label
        ]
        candidates.sort(key=lambda row: float(row.get("confidence") or 0.0))
        low_count = samples_per_pair // 2
        high_count = samples_per_pair - low_count
        low = candidates[:low_count]
        high = candidates[-high_count:] if high_count else []
        chosen = low + high
        if len(chosen) < samples_per_pair:
            chosen_ids = {row["record_id"] for row in chosen}
            remaining = [row for row in candidates if row["record_id"] not in chosen_ids]
            rng.shuffle(remaining)
            chosen.extend(remaining[: samples_per_pair - len(chosen)])
        for row in chosen:
            if row["record_id"] not in used_ids:
                selected.append(row)
                used_ids.add(row["record_id"])
    return selected


def select_controls(
    predictions: list[dict[str, str]],
    labels: set[str],
    controls_per_class: int,
    rng: random.Random,
    used_ids: set[str],
) -> list[dict[str, str]]:
    """Select correctly classified controls across the involved true classes."""
    controls: list[dict[str, str]] = []
    for label in sorted(labels):
        candidates = [
            row for row in predictions
            if row["true_label"] == label
            and row["predicted_label"] == label
            and row["record_id"] not in used_ids
        ]
        candidates.sort(key=lambda row: float(row.get("confidence") or 0.0))
        # Mix confident and less-confident correct predictions.
        count = min(controls_per_class, len(candidates))
        low_count = count // 2
        chosen = candidates[:low_count] + candidates[-(count - low_count):]
        for row in chosen:
            if row["record_id"] not in used_ids:
                controls.append(row)
                used_ids.add(row["record_id"])
    return controls


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write enriched review metadata to a UTF-8 CSV file."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Create the review bundle, copy available source audio, and write an HTML index."""
    parser = argparse.ArgumentParser(
        description="Export a curated EnvironmentalCNN raw-audio review set."
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, default=None,
                        help="Optional root containing source audio files.")
    parser.add_argument("--samples-per-pair", type=int, default=10)
    parser.add_argument("--pair-limit", type=int, default=8)
    parser.add_argument("--controls-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args()

    if args.samples_per_pair < 1 or args.pair_limit < 1:
        parser.error("--samples-per-pair and --pair-limit must be positive.")
    if args.controls_per_class < 0:
        parser.error("--controls-per-class cannot be negative.")

    predictions = read_csv(args.predictions_csv)
    required = {
        "record_id", "true_label", "predicted_label", "confidence",
        "source_dataset", "source_audio_path",
    }
    missing = required - set(predictions[0] if predictions else [])
    if missing:
        raise ValueError(f"Predictions CSV is missing columns: {sorted(missing)}")

    manifest = read_manifest(args.dataset_manifest)
    errors = [
        row for row in predictions
        if row.get("true_label") != row.get("predicted_label")
    ]
    rng = random.Random(args.seed)
    selected_errors = select_pair_samples(
        errors, args.samples_per_pair, args.pair_limit, rng
    )
    involved_labels = {
        row["true_label"] for row in selected_errors
    } | {
        row["predicted_label"] for row in selected_errors
    }
    used_ids = {row["record_id"] for row in selected_errors}
    controls = select_controls(
        predictions, involved_labels, args.controls_per_class, rng, used_ids
    )

    output_dir = args.output_dir.resolve()
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    review_rows: list[dict[str, Any]] = []
    missing_audio: list[str] = []
    copied: dict[str, str] = {}

    for index, prediction in enumerate(selected_errors + controls, start=1):
        record_id = prediction["record_id"]
        source = manifest.get(record_id, {})
        raw_audio_path = prediction.get("source_audio_path") or source.get("audio_path", "")
        source_dataset = prediction.get("source_dataset") or source.get("source_dataset", "")
        source_path = resolve_audio_path(raw_audio_path, args.audio_root, source_dataset)
        audio_rel = ""

        if source_path.is_file():
            if record_id not in copied:
                safe_name = f"{index:03d}_{record_id}{source_path.suffix or '.wav'}"
                destination = audio_dir / safe_name
                shutil.copy2(source_path, destination)
                copied[record_id] = destination.relative_to(output_dir).as_posix()
            audio_rel = copied[record_id]
        else:
            missing_audio.append(record_id)

        review_rows.append({
            "review_id": f"R{index:03d}",
            "sample_type": "error" if prediction in selected_errors else "control",
            "record_id": record_id,
            "true_label": prediction.get("true_label", ""),
            "predicted_label": prediction.get("predicted_label", ""),
            "confidence": prediction.get("confidence", ""),
            "true_probability": prediction.get("true_probability", ""),
            "top_2": prediction.get("top_2", ""),
            "top_2_probability": prediction.get("top_2_probability", ""),
            "source_dataset": source_dataset,
            "source_dataset_id": prediction.get("source_dataset_id", ""),
            "source_labels": " | ".join(source.get("source_labels", [])),
            "title": source.get("title", prediction.get("attribution", "")),
            "uploader": source.get("uploader", ""),
            "license": prediction.get("license") or source.get("license", ""),
            "attribution": prediction.get("attribution") or source.get("attribution", ""),
            "source_audio_path": str(source_path),
            "copied_audio": audio_rel,
            "split": source.get("split", "test"),
            "review_decision": "",
            "review_notes": "",
        })

    metadata_path = output_dir / "review_samples.csv"
    write_csv(metadata_path, review_rows)

    # Keep a compact HTML player page alongside the CSV for manual listening.
    cards = []
    for row in review_rows:
        audio_html = (
            f'<audio controls preload="none" src="{html.escape(row["copied_audio"])}"></audio>'
            if row["copied_audio"] else "<em>Audio nicht gefunden – Pfad in CSV prüfen.</em>"
        )
        cards.append(f"""
        <section>
          <h2>{html.escape(row['review_id'])} · {html.escape(row['sample_type'])}</h2>
          <p><b>Wahr:</b> {html.escape(row['true_label'])}
             &nbsp; <b>Vorhersage:</b> {html.escape(row['predicted_label'])}
             &nbsp; <b>Confidence:</b> {html.escape(str(row['confidence']))}</p>
          <p><b>Quelle:</b> {html.escape(row['source_dataset'])}
             · <b>Titel:</b> {html.escape(str(row['title']))}</p>
          <p><b>Original-Labels:</b> {html.escape(row['source_labels'])}</p>
          <p><b>Lizenz:</b> {html.escape(str(row['license']))}
             · <b>Attribution:</b> {html.escape(str(row['attribution']))}</p>
          {audio_html}
          <p>Review: ________________________________</p>
        </section>""")

    html_path = output_dir / "review_index.html"
    html_path.write_text(
        "<!doctype html><html lang='de'><meta charset='utf-8'>"
        "<title>CAEVRIS Environmental Audio Review</title>"
        "<style>body{font:15px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem}"
        "section{border:1px solid #bbb;border-radius:8px;padding:1rem;margin:1rem 0}"
        "audio{width:min(100%,600px)}</style>"
        "<h1>CAEVRIS EnvironmentalCNN – Audio Review</h1>"
        "<p>Fehlklassifikationen und korrekt klassifizierte Kontrollen. "
        "Bitte Labels erst nach dem Anhören bewerten.</p>"
        + "".join(cards) + "</html>",
        encoding="utf-8",
    )

    summary = {
        "prediction_rows": len(predictions),
        "error_rows": len(errors),
        "selected_error_samples": len(selected_errors),
        "selected_control_samples": len(controls),
        "total_review_samples": len(review_rows),
        "audio_files_copied": len(copied),
        "audio_files_missing": len(missing_audio),
        "missing_record_ids": missing_audio,
        "top_confusion_pairs": [
            {"true_label": true, "predicted_label": pred, "count": count}
            for (true, pred), count in Counter(
                (row["true_label"], row["predicted_label"])
                for row in errors
            ).most_common(args.pair_limit)
        ],
        "outputs": {
            "metadata_csv": str(metadata_path),
            "html_index": str(html_path),
            "audio_directory": str(audio_dir),
        },
        "note": "This script does not modify model weights, predictions, or dataset labels.",
    }
    (output_dir / "review_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

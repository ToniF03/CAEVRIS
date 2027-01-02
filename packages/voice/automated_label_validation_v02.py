#!/usr/bin/env python3
"""
CAEVRIS automated label validation V02.

Uses the complete CLAP class-score vector, PANNs mapped top tags, CAEVRIS
prediction, and optional manual screening decisions. It generates evidence
rankings and conservative recommendations. It never edits training labels.

Example:
    uv run python automated_label_validation_v02.py `
        --audit-csv "reports/environmental/audio_review_v01/automated_v02_1/automated_audio_audit_v02_1.csv" `
        --manual-file "reports/environmental/audio_review_v01/caevris_audio_manual_screening_v02_1.xlsx" `
        --output-dir "reports/environmental/audio_review_v01/label_validation_v02"
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

CLASSES = (
    "animal_sound",
    "background_noise",
    "environmental_sound",
    "human_speech",
    "human_vocalization",
    "impact_sound",
    "mechanical_sound",
    "music_sound",
)
MANUAL_VALID = {"correct", "relabel", "model error", "taxonomy issue", "unclear"}


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-csv", required=True, type=Path)
    parser.add_argument("--manual-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--panns-absolute-threshold", type=float, default=0.05)
    parser.add_argument("--panns-relative-threshold", type=float, default=0.65)
    parser.add_argument("--clap-top-k", type=int, default=5, choices=range(1, 9))
    parser.add_argument("--panns-top-k", type=int, default=10, choices=range(1, 11))
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, Any]]:
    """Load CSV records using UTF-8 with BOM support."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_manual(path: Path) -> list[dict[str, Any]]:
    """Load manual screening records from CSV or XLSX."""
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Manual file must be .xlsx or .csv.")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Install openpyxl with: uv add openpyxl") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet_name = "Manuelles Screening" if "Manuelles Screening" in workbook.sheetnames else workbook.sheetnames[0]
    sheet = workbook[sheet_name]
    iterator = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() if value is not None else "" for value in next(iterator)]
    records = [dict(zip(headers, values)) for values in iterator if any(v is not None for v in values)]
    workbook.close()
    return records


def text(value: Any) -> str:
    """Return a trimmed string for an optional value."""
    return "" if value is None else str(value).strip()


def number(value: Any) -> float | None:
    """Convert a value to float, returning None for invalid values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_json(value: Any, default: Any) -> Any:
    """Parse a JSON cell safely and return a default on malformed input."""
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default


def index_manual(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index manual records by Review-ID and reject duplicate identifiers."""
    result = {}
    for record in records:
        key = text(record.get("Review-ID") or record.get("review_id"))
        if key:
            if key in result:
                raise ValueError(f"Duplicate manual Review-ID: {key}")
            result[key] = record
    return result


def clap_ranked_scores(record: dict[str, Any]) -> list[tuple[str, float]]:
    """Return all valid CLAP class scores sorted from highest to lowest."""
    raw = parse_json(record.get("clap_class_scores"), {})
    scores = []
    for label, score in raw.items():
        value = number(score)
        if label in CLASSES and value is not None:
            scores.append((label, value))
    return sorted(scores, key=lambda item: item[1], reverse=True)


def panns_ranked_classes(
    record: dict[str, Any],
    absolute_threshold: float,
    relative_threshold: float,
    top_k: int,
) -> list[dict[str, Any]]:
    """Aggregate eligible PANNs tags by mapped class without weak-tag promotion."""
    tags = parse_json(record.get("panns_mapped_tags"), [])
    tags = tags[:top_k]
    dominant = number(record.get("panns_top1_score")) or 0.0
    threshold = max(absolute_threshold, dominant * relative_threshold)
    class_scores: dict[str, float] = {}
    contributing_tags: dict[str, list[str]] = {}
    for tag in tags:
        label = tag.get("mapped_class")
        score = number(tag.get("score")) or 0.0
        if label not in CLASSES or score < threshold:
            continue
        class_scores[label] = class_scores.get(label, 0.0) + score
        contributing_tags.setdefault(label, []).append(text(tag.get("tag")))
    ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
    return [
        {
            "class": label,
            "score": round(score, 6),
            "tags": contributing_tags.get(label, []),
            "rank": rank,
        }
        for rank, (label, score) in enumerate(ranked, start=1)
    ]


def rank_points(
    ranked: list[tuple[str, float]],
    top_k: int,
    weight: float,
) -> dict[str, float]:
    """Convert model ranks to bounded heuristic points, not probabilities."""
    result = {}
    for rank, (label, _) in enumerate(ranked[:top_k], start=1):
        result[label] = weight * (top_k - rank + 1) / top_k
    return result


def evaluate_record(
    record: dict[str, Any],
    manual: dict[str, Any] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fuse rank-based model evidence and preserve manual decisions as overrides."""
    rid = text(record.get("review_id"))
    truth = text(record.get("true_label"))
    caevris = text(record.get("predicted_label"))
    clap = clap_ranked_scores(record)
    panns = panns_ranked_classes(
        record,
        args.panns_absolute_threshold,
        args.panns_relative_threshold,
        args.panns_top_k,
    )
    clap_points = rank_points(clap, args.clap_top_k, 1.0)
    panns_ranked = [(item["class"], item["score"]) for item in panns]
    panns_points = rank_points(panns_ranked, min(args.panns_top_k, max(1, len(panns_ranked))), 1.0)
    model_points: dict[str, float] = {}
    for label, points in clap_points.items():
        model_points[label] = model_points.get(label, 0.0) + points
    for label, points in panns_points.items():
        model_points[label] = model_points.get(label, 0.0) + points

    # CAEVRIS is retained as a separate signal with deliberately lower weight.
    if caevris in CLASSES:
        model_points[caevris] = model_points.get(caevris, 0.0) + 0.5

    ranked_fusion = sorted(model_points.items(), key=lambda item: item[1], reverse=True)
    top_label = ranked_fusion[0][0] if ranked_fusion else ""
    top_score = ranked_fusion[0][1] if ranked_fusion else 0.0
    second_score = ranked_fusion[1][1] if len(ranked_fusion) > 1 else 0.0
    margin = top_score - second_score

    manual_decision = text((manual or {}).get("Manuelle Entscheidung")).lower()
    manual_note = text((manual or {}).get("Manuelle Notizen"))
    listened = text((manual or {}).get("Audio angehört"))
    recommendation = "keep_existing_label_pending_review"
    status = "mixed_evidence"
    proposed = truth
    rationale = []

    if manual_decision:
        if manual_decision not in MANUAL_VALID:
            status = "manual_decision_unrecognized"
            recommendation = "manual_review_required"
            rationale.append("Unrecognized manual decision.")
        elif manual_decision == "correct":
            status = "manual_label_confirmed"
            recommendation = "keep_existing_label"
            rationale.append("Manual screening confirms the existing label.")
        elif manual_decision == "model error":
            status = "manual_caevris_error"
            recommendation = "keep_existing_label"
            rationale.append("Manual screening marks CAEVRIS prediction as an error.")
        elif manual_decision == "taxonomy issue":
            status = "manual_taxonomy_issue"
            recommendation = "taxonomy_review_required"
            rationale.append("Manual screening flags a taxonomy issue.")
        elif manual_decision == "unclear":
            status = "manual_unclear"
            recommendation = "manual_review_required"
            rationale.append("Manual screening marks the sample unclear.")
        elif manual_decision == "relabel":
            target = manual_note.lower()
            if target not in CLASSES:
                status = "manual_relabel_target_invalid"
                recommendation = "manual_review_required"
                rationale.append(f"Manual target '{manual_note}' is not a CAEVRIS class.")
            elif target == truth:
                status = "manual_relabel_same_as_existing"
                recommendation = "keep_existing_label"
                rationale.append("Manual target equals the existing label.")
            else:
                status = "manual_relabel_candidate"
                recommendation = "manual_label_change_candidate"
                proposed = target
                rationale.append("Valid manual label-change proposal; approval still required.")
    else:
        clap_top = clap[0][0] if clap else ""
        panns_top = panns[0]["class"] if panns else ""
        source_votes = [
            label for label in (clap_top, panns_top, caevris)
            if label in CLASSES
        ]
        vote_counts = Counter(source_votes)
        voted_label, vote_count = vote_counts.most_common(1)[0] if vote_counts else ("", 0)
        dissent_count = len(source_votes) - vote_count

        if voted_label and voted_label != truth and vote_count == 3:
            status = "three_source_alternative_agreement"
            recommendation = "automatic_candidate_high_evidence"
            proposed = voted_label
            rationale.append(
                "CLAP, eligible PANNs mapping, and CAEVRIS prediction agree against the current label."
            )
        elif voted_label and voted_label != truth and vote_count == 2 and dissent_count == 0:
            status = "two_source_alternative_agreement"
            recommendation = "candidate_for_dataset_owner_approval"
            proposed = voted_label
            rationale.append(
                "Two available sources agree against the current label; a third source is unavailable."
            )
        elif voted_label and voted_label != truth and vote_count == 2 and dissent_count > 0:
            status = "two_sources_with_dissent"
            recommendation = "conflicting_evidence_candidate"
            proposed = voted_label
            rationale.append(
                "Two sources support an alternative, but another source disagrees. Do not auto-accept."
            )
        elif voted_label == truth and vote_count >= 2:
            status = "multi_source_supports_existing_label"
            recommendation = "keep_existing_label"
            rationale.append("At least two sources support the current ground-truth label.")
        else:
            status = "mixed_or_low_agreement_evidence"
            recommendation = "keep_existing_label_pending_review"
            rationale.append(
                "No alternative class has sufficient multi-source agreement. Rank fusion is informational only."
            )

    return {
        "review_id": rid,
        "sample_type": text(record.get("sample_type")),
        "audio_file": text(record.get("title")),
        "copied_audio": text(record.get("copied_audio")),
        "ground_truth_original": truth,
        "caevris_prediction": caevris,
        "caevris_confidence_raw": record.get("confidence", ""),
        "clap_top5": json.dumps(
            [{"class": label, "similarity": round(score, 6)} for label, score in clap[:5]],
            ensure_ascii=False,
        ),
        "panns_eligible_top10": json.dumps(panns, ensure_ascii=False),
        "clap_top1": clap[0][0] if clap else "",
        "panns_eligible_top1": panns[0]["class"] if panns else "",
        "panns_mapping_status": text(record.get("panns_mapping_status")),
        "source_top1_votes": json.dumps(
            {"clap": clap[0][0] if clap else "",
             "panns": panns[0]["class"] if panns else "",
             "caevris": caevris},
            ensure_ascii=False,
        ),
        "fusion_ranked_scores": json.dumps(
            [{"class": label, "heuristic_score": round(score, 4)} for label, score in ranked_fusion],
            ensure_ascii=False,
        ),
        "fusion_top_class": top_label,
        "fusion_top_score": round(top_score, 4),
        "fusion_margin": round(margin, 4),
        "manual_decision": manual_decision,
        "manual_note": manual_note,
        "manual_audio_listened": listened,
        "validation_status": status,
        "recommendation": recommendation,
        "proposed_label": proposed,
        "rationale": " ".join(rationale),
        "source_audit_status": text(record.get("audit_status")),
        "source_review_priority": text(record.get("review_priority")),
    }


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Write result records to UTF-8 CSV."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    """Run V02 validation and write CSV and JSON outputs."""
    args = parse_args()
    audit = load_csv(args.audit_csv)
    manual_records = load_manual(args.manual_file)
    manual_index = index_manual(manual_records)
    audit_ids = [text(row.get("review_id")) for row in audit]
    if len(audit_ids) != len(set(audit_ids)):
        raise ValueError("Duplicate review_id values in audit CSV.")

    try:
        from tqdm import tqdm
        iterator = tqdm(audit, desc="Evidence fusion", unit="sample")
    except ImportError:
        print("tqdm unavailable; running without progress bar.", flush=True)
        iterator = audit

    results = [
        evaluate_record(row, manual_index.get(text(row.get("review_id"))), args)
        for row in iterator
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "automated_label_validation_v02.csv"
    json_path = args.output_dir / "automated_label_validation_summary_v02.json"
    write_csv(csv_path, results)

    summary = {
        "version": "v02",
        "samples": len(results),
        "validation_status_counts": dict(Counter(row["validation_status"] for row in results)),
        "recommendation_counts": dict(Counter(row["recommendation"] for row in results)),
        "manual_decision_counts": dict(Counter(row["manual_decision"] or "not_manually_reviewed" for row in results)),
        "automatic_candidate_count": sum(row["recommendation"] == "automatic_candidate_high_evidence" for row in results),
        "manual_label_change_candidates": sum(row["recommendation"] == "manual_label_change_candidate" for row in results),
        "source_labels_modified": False,
        "training_data_modified": False,
        "score_interpretation": (
            "Fusion scores are heuristic rank points, not probabilities or calibrated confidence. "
            "CLAP similarities and PANNs AudioSet scores are retained as raw evidence."
        ),
        "thresholds": {
            "clap_top_k": args.clap_top_k,
            "panns_top_k": args.panns_top_k,
            "panns_absolute_threshold": args.panns_absolute_threshold,
            "panns_relative_threshold": args.panns_relative_threshold,
        },
        "unmatched_manual_review_ids": sorted(set(manual_index) - set(audit_ids)),
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    print("\nValidation complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nCSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create one-row-per-record environmental error reports without label double-counting."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load_json(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 JSON object and reject non-object roots."""
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _labels(value: Any) -> list[str]:
    """Normalize source labels into a sorted, unique list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        raise ValueError(f"Unsupported source_labels value: {type(value).__name__}")
    return sorted({str(item).strip() for item in values if str(item).strip()})


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    """Write UTF-8-with-BOM CSV for reliable opening in Windows Excel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_source_label_records(
    predictions_csv: str | Path,
    source_manifest: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Join predictions to original labels and aggregate each record only once per label."""
    predictions_path = Path(predictions_csv).resolve()
    source_path = Path(source_manifest).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    source_payload = _load_json(source_path)
    source_records = source_payload.get("records")
    if not isinstance(source_records, list):
        raise ValueError("Source manifest must contain a records list.")

    source_by_id: dict[str, dict[str, Any]] = {}
    try:
        from tqdm import tqdm
        source_iterator = tqdm(source_records, desc="Indexing source records", unit="record")
    except ImportError:
        source_iterator = source_records

    for record in source_iterator:
        record_id = str(record.get("record_id", ""))
        if not record_id:
            raise ValueError("Source manifest contains a record without record_id.")
        if record_id in source_by_id:
            raise ValueError(f"Duplicate source record_id: {record_id}")
        source_by_id[record_id] = record

    with predictions_path.open("r", newline="", encoding="utf-8-sig") as stream:
        predictions = list(csv.DictReader(stream))
    if not predictions:
        raise ValueError("Predictions CSV is empty.")

    prediction_ids = [str(row.get("record_id", "")) for row in predictions]
    if any(not record_id for record_id in prediction_ids):
        raise ValueError("Predictions CSV contains a row without record_id.")
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("Predictions CSV contains duplicate record_id values.")

    missing = sorted(set(prediction_ids) - set(source_by_id))
    if missing:
        raise ValueError(
            f"Original source manifest is missing {len(missing)} prediction records; "
            f"first IDs: {missing[:5]}"
        )

    rows: list[dict[str, Any]] = []
    label_totals: Counter[str] = Counter()
    label_errors: Counter[str] = Counter()
    label_confusions: Counter[tuple[str, str, str]] = Counter()
    pair_totals: Counter[tuple[str, str]] = Counter()
    pair_errors: Counter[tuple[str, str]] = Counter()
    source_totals: Counter[str] = Counter()
    source_errors: Counter[str] = Counter()

    try:
        from tqdm import tqdm
        prediction_iterator = tqdm(predictions, desc="Joining predictions", unit="record")
    except ImportError:
        prediction_iterator = predictions

    for prediction in prediction_iterator:
        record_id = str(prediction["record_id"])
        original = source_by_id[record_id]
        source_labels = _labels(original.get("source_labels"))
        true_label = prediction.get("true_label", "")
        predicted_label = prediction.get("predicted_label", "")
        correct = str(prediction.get("correct", "")).strip().lower() in {"true", "1", "yes"}
        source_dataset = str(original.get("source_dataset") or "UNKNOWN")
        source_subsource = str(original.get("source_subsource") or "UNKNOWN")

        row = {
            "record_id": record_id,
            "correct": correct,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "top1_probability": prediction.get("top1_probability", ""),
            "top2_label": prediction.get("top2_label", ""),
            "top2_probability": prediction.get("top2_probability", ""),
            "top3_label": prediction.get("top3_label", ""),
            "top3_probability": prediction.get("top3_probability", ""),
            "source_dataset": source_dataset,
            "source_subsource": source_subsource,
            "source_dataset_id": original.get("source_dataset_id", ""),
            "source_labels": json.dumps(source_labels, ensure_ascii=False),
            "split_group": original.get("split_group", ""),
            "license": original.get("license", ""),
            "attribution": original.get("attribution", ""),
            "source_audio_sha256": original.get("source_audio_sha256", ""),
            "feature_path": prediction.get("feature_path", ""),
        }
        rows.append(row)

        pair = (true_label, predicted_label)
        pair_totals[pair] += 1
        pair_errors[pair] += int(not correct)
        source_totals[source_dataset] += 1
        source_errors[source_dataset] += int(not correct)

        # A sample contributes at most once to each distinct original source label.
        for source_label in source_labels:
            label_totals[source_label] += 1
            label_errors[source_label] += int(not correct)
            label_confusions[(source_label, true_label, predicted_label)] += 1

    fields = list(rows[0].keys())
    _write_csv(output / "source_label_records.csv", fields, rows)

    label_rows = []
    for label, count in label_totals.most_common():
        errors = label_errors[label]
        label_rows.append({
            "source_label": label,
            "samples": count,
            "errors": errors,
            "correct": count - errors,
            "error_rate": errors / count if count else 0.0,
        })
    _write_csv(
        output / "source_label_metrics.csv",
        ["source_label", "samples", "errors", "correct", "error_rate"],
        label_rows,
    )

    confusion_rows = []
    for (source_label, true_label, predicted_label), count in label_confusions.most_common():
        confusion_rows.append({
            "source_label": source_label,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "samples": count,
            "errors": count if true_label != predicted_label else 0,
        })
    _write_csv(
        output / "source_label_confusions.csv",
        ["source_label", "true_label", "predicted_label", "samples", "errors"],
        confusion_rows,
    )

    pair_rows = [
        {
            "true_label": true_label,
            "predicted_label": predicted_label,
            "samples": count,
            "errors": pair_errors[(true_label, predicted_label)],
            "error_rate": pair_errors[(true_label, predicted_label)] / count,
        }
        for (true_label, predicted_label), count in pair_totals.most_common()
    ]
    _write_csv(
        output / "record_level_confusions.csv",
        ["true_label", "predicted_label", "samples", "errors", "error_rate"],
        pair_rows,
    )

    source_rows = [
        {
            "source_dataset": source,
            "samples": count,
            "errors": source_errors[source],
            "correct": count - source_errors[source],
            "error_rate": source_errors[source] / count,
        }
        for source, count in source_totals.most_common()
    ]
    _write_csv(
        output / "record_level_sources.csv",
        ["source_dataset", "samples", "errors", "correct", "error_rate"],
        source_rows,
    )

    report = {
        "schema_version": 1,
        "analysis": "CAEVRIS source-label records V0.1",
        "prediction_records": len(predictions),
        "source_records_indexed": len(source_by_id),
        "records_joined": len(rows),
        "records_counted_once_in_confusion": len(rows),
        "unique_source_labels": len(label_totals),
        "multi_label_records": sum(
            len(_labels(source_by_id[str(row["record_id"])].get("source_labels"))) > 1
            for row in predictions
        ),
        "label_metrics_are_overlapping": True,
        "record_level_confusions_are_non_overlapping": True,
        "files": {
            "records": "source_label_records.csv",
            "source_label_metrics": "source_label_metrics.csv",
            "source_label_confusions": "source_label_confusions.csv",
            "record_level_confusions": "record_level_confusions.csv",
            "record_level_sources": "record_level_sources.csv",
        },
    }
    (output / "source_label_records_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "status": "ok",
        "records_joined": len(rows),
        "multi_label_records": report["multi_label_records"],
        "unique_source_labels": len(label_totals),
        "output_dir": str(output),
    }

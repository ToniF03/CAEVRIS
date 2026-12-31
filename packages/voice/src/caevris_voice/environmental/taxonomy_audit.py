"""Audit source-label mappings, ambiguity, support, and model confusions."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file and return its rows as dictionaries."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a UTF-8-with-BOM CSV file for Windows spreadsheet compatibility."""
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _parse_labels(value: str) -> list[str]:
    """Parse the JSON-encoded source-label list and remove duplicate labels."""
    parsed = json.loads(value or "[]")
    if not isinstance(parsed, list):
        raise ValueError("source_labels must be a JSON list.")
    return sorted({str(label).strip() for label in parsed if str(label).strip()})


def audit_taxonomy(
    records_csv: str | Path,
    output_dir: str | Path,
    *,
    min_support: int = 20,
    ambiguity_min_count: int = 5,
    ambiguity_min_share: float = 0.10,
    high_error_rate: float = 0.40,
) -> dict[str, Any]:
    """Create label-level mapping and confusion audits without changing training data."""
    if min_support < 1 or ambiguity_min_count < 1:
        raise ValueError("Support thresholds must be positive.")
    if not 0.0 <= ambiguity_min_share <= 1.0:
        raise ValueError("ambiguity_min_share must be between 0 and 1.")
    if not 0.0 <= high_error_rate <= 1.0:
        raise ValueError("high_error_rate must be between 0 and 1.")

    rows = _read_csv(records_csv)
    if not rows:
        raise ValueError("The source-label records CSV is empty.")
    required = {
        "record_id", "true_label", "predicted_label", "correct", "source_labels",
        "source_dataset", "source_subsource",
    }
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing_columns))}")

    # One record is counted once for each distinct original tag, never once per duplicate tag.
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "samples": 0, "errors": 0, "class_counts": Counter(),
            "confusions": Counter(), "datasets": Counter(),
        }
    )
    seen_ids: set[str] = set()
    for row in rows:
        record_id = row["record_id"]
        if record_id in seen_ids:
            raise ValueError(f"Duplicate record_id in records CSV: {record_id}")
        seen_ids.add(record_id)
        true_label = row["true_label"]
        predicted_label = row["predicted_label"]
        correct = row["correct"].strip().lower() in {"true", "1", "yes"}
        dataset = row["source_dataset"] or "UNKNOWN"
        for source_label in _parse_labels(row["source_labels"]):
            item = stats[source_label]
            item["samples"] += 1
            item["errors"] += int(not correct)
            item["class_counts"][true_label] += 1
            item["confusions"][(true_label, predicted_label)] += 1
            item["datasets"][dataset] += 1

    label_rows: list[dict[str, Any]] = []
    ambiguity_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    for label, item in sorted(stats.items()):
        samples = item["samples"]
        class_counts: Counter[str] = item["class_counts"]
        dominant_class, dominant_count = class_counts.most_common(1)[0]
        distribution = [
            {"class": name, "count": count, "share": count / samples}
            for name, count in class_counts.most_common()
        ]
        supported = [
            part for part in distribution
            if part["count"] >= ambiguity_min_count
            and part["share"] >= ambiguity_min_share
        ]
        error_rate = item["errors"] / samples
        is_ambiguous = len(supported) > 1
        reasons = []
        if samples < min_support:
            reasons.append("low_support")
        if is_ambiguous:
            reasons.append("maps_to_multiple_classes")
        if error_rate >= high_error_rate:
            reasons.append("high_error_rate")
        label_rows.append({
            "source_label": label,
            "samples": samples,
            "errors": item["errors"],
            "error_rate": error_rate,
            "dominant_class": dominant_class,
            "dominant_class_share": dominant_count / samples,
            "mapped_class_count": len(class_counts),
            "supported_class_count": len(supported),
            "class_distribution_json": json.dumps(distribution, ensure_ascii=False),
            "datasets_json": json.dumps(item["datasets"], ensure_ascii=False),
            "audit_flags": ";".join(reasons),
        })
        if reasons:
            ambiguity_rows.append({
                "source_label": label,
                "samples": samples,
                "error_rate": error_rate,
                "dominant_class": dominant_class,
                "dominant_class_share": dominant_count / samples,
                "class_distribution_json": json.dumps(distribution, ensure_ascii=False),
                "datasets_json": json.dumps(item["datasets"], ensure_ascii=False),
                "audit_flags": ";".join(reasons),
                "review_recommendation": (
                    "Review original examples and annotation semantics; do not remap automatically."
                ),
            })
        for (true_label, predicted_label), count in item["confusions"].most_common():
            confusion_rows.append({
                "source_label": label,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "samples": count,
                "errors": 0 if true_label == predicted_label else count,
            })

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output / "taxonomy_label_audit.csv",
        ["source_label", "samples", "errors", "error_rate", "dominant_class",
         "dominant_class_share", "mapped_class_count", "supported_class_count",
         "class_distribution_json", "datasets_json", "audit_flags"],
        label_rows,
    )
    _write_csv(
        output / "taxonomy_review_queue.csv",
        ["source_label", "samples", "error_rate", "dominant_class",
         "dominant_class_share", "class_distribution_json", "datasets_json",
         "audit_flags", "review_recommendation"],
        ambiguity_rows,
    )
    _write_csv(
        output / "taxonomy_label_confusions.csv",
        ["source_label", "true_label", "predicted_label", "samples", "errors"],
        confusion_rows,
    )

    ambiguous_count = sum("maps_to_multiple_classes" in row["audit_flags"] for row in label_rows)
    low_support_count = sum("low_support" in row["audit_flags"] for row in label_rows)
    high_error_count = sum("high_error_rate" in row["audit_flags"] for row in label_rows)
    report = {
        "schema_version": 1,
        "analysis": "CAEVRIS taxonomy audit V0.1",
        "records_analyzed": len(rows),
        "unique_source_labels": len(label_rows),
        "review_queue_count": len(ambiguity_rows),
        "ambiguous_mapping_count": ambiguous_count,
        "low_support_count": low_support_count,
        "high_error_rate_count": high_error_count,
        "thresholds": {
            "min_support": min_support,
            "ambiguity_min_count": ambiguity_min_count,
            "ambiguity_min_share": ambiguity_min_share,
            "high_error_rate": high_error_rate,
        },
        "important_note": (
            "Flags are review candidates, not automatic evidence of a wrong mapping. "
            "Multi-label recordings can legitimately contain multiple sound events."
        ),
        "files": {
            "label_audit": "taxonomy_label_audit.csv",
            "review_queue": "taxonomy_review_queue.csv",
            "label_confusions": "taxonomy_label_confusions.csv",
        },
    }
    (output / "taxonomy_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "status": "ok",
        "records_analyzed": len(rows),
        "unique_source_labels": len(label_rows),
        "review_queue_count": len(ambiguity_rows),
        "ambiguous_mapping_count": ambiguous_count,
        "output_dir": str(output),
    }

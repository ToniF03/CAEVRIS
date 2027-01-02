#!/usr/bin/env python3
"""
Investigate unresolved CAEVRIS audio-label cases using existing V02 evidence.

The script does not load or listen to audio and never changes training labels.
It reads the V02 validation CSV, extracts the stored CLAP/PANNs/CAEVRIS
evidence, prioritizes unresolved cases, and writes review-ready reports.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


UNRESOLVED_RECOMMENDATIONS = {
    "keep_existing_label_pending_review",
    "candidate_for_dataset_owner_approval",
    "conflicting_evidence_candidate",
    "manual_review_required",
}


def parse_json_field(value: str | None, default: Any) -> Any:
    """Parse a JSON value stored in a CSV cell, returning a safe default on failure."""
    if value is None or not str(value).strip():
        return default
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def get_ranked_class(items: Any, class_key: str) -> tuple[str | None, int | None]:
    """Return the leading class and its one-based rank from a ranked JSON list."""
    if not isinstance(items, list):
        return None, None
    for rank, item in enumerate(items, start=1):
        if isinstance(item, dict) and item.get(class_key):
            return str(item[class_key]), rank
    return None, None


def get_class_rank(items: Any, class_name: str, class_key: str) -> int | None:
    """Find the one-based rank of a requested class in a ranked JSON list."""
    if not isinstance(items, list):
        return None
    for rank, item in enumerate(items, start=1):
        if isinstance(item, dict) and item.get(class_key) == class_name:
            return rank
    return None


def safe_float(value: Any) -> float | None:
    """Convert a value to float, returning None when it is missing or invalid."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def progress(items: list[dict[str, Any]]):
    """Yield records with tqdm progress when installed, otherwise use a plain iterator."""
    try:
        from tqdm import tqdm
        return tqdm(items, desc="Investigating unresolved samples", unit="sample")
    except ImportError:
        print("tqdm not installed; continuing without a progress bar.")
        return items


def classify_evidence(row: dict[str, Any]) -> dict[str, Any]:
    """Summarize source agreement and assign a conservative investigation category."""
    gt = str(row.get("ground_truth_original") or "").strip()
    caevris = str(row.get("caevris_prediction") or "").strip()
    clap_items = parse_json_field(row.get("clap_top5"), [])
    panns_items = parse_json_field(row.get("panns_eligible_top10"), [])

    clap_top, clap_rank = get_ranked_class(clap_items, "class")
    panns_top, panns_rank = get_ranked_class(panns_items, "class")

    sources = {
        "caevris": caevris or None,
        "clap": clap_top,
        "panns": panns_top,
    }
    available = {name: label for name, label in sources.items() if label}
    alternative_votes = Counter(
        label for label in available.values() if label != gt
    )
    existing_votes = sum(label == gt for label in available.values())

    alternative_label = None
    alternative_count = 0
    if alternative_votes:
        alternative_label, alternative_count = alternative_votes.most_common(1)[0]

    clap_gt_rank = get_class_rank(clap_items, gt, "class")
    panns_gt_rank = get_class_rank(panns_items, gt, "class")

    validation_status = str(row.get("validation_status") or "")
    distinct_alternatives = set(alternative_votes)

    if validation_status == "manual_relabel_target_invalid":
        pattern = "invalid_manual_relabel_target"
        priority = "high"
        action = "Resolve the invalid manual target against the eight-class taxonomy; do not infer a replacement."
    elif alternative_count >= 2 and len(available) == 2:
        pattern = "two_sources_agree_alternative_third_unavailable"
        priority = "high"
        action = "Inspect the two agreeing sources; the missing third source prevents stronger confirmation."
    elif alternative_count >= 2 and len(available) > alternative_count:
        pattern = "alternative_agreement_with_dissent"
        priority = "high"
        action = "Resolve the disagreement using stored raw evidence and taxonomy definitions."
    elif alternative_count >= 2:
        pattern = "multiple_sources_agree_on_alternative"
        priority = "high"
        action = "Inspect the alternative class evidence; do not relabel automatically."
    elif len(distinct_alternatives) > 1:
        pattern = "split_alternative_predictions"
        priority = "medium"
        action = "Compare the competing alternative classes and their stored rank positions."
    elif alternative_count == 1 and existing_votes >= 1:
        pattern = "single_alternative_source"
        priority = "medium"
        action = "Check whether the alternative source is a known class-confusion pattern."
    elif existing_votes >= 2:
        pattern = "existing_label_supported"
        priority = "low"
        action = "Retain the current label provisionally; no manual listening indicated yet."
    else:
        pattern = "weak_or_incomplete_evidence"
        priority = "medium"
        action = "Inspect class rankings and mapping coverage; retain label pending evidence."

    # A model prediction equal to GT is not independent confirmation of the source label,
    # but it is still recorded as one of the three evidence streams.
    rationale_parts = [
        f"GT={gt or 'missing'}",
        f"CAEVRIS={caevris or 'unavailable'}",
        f"CLAP={clap_top or 'unavailable'} (rank {clap_rank or '—'})",
        f"PANNs={panns_top or 'unavailable'} (rank {panns_rank or '—'})",
        f"votes_for_existing={existing_votes}",
        f"top_alternative={alternative_label or 'none'} ({alternative_count} source(s))",
    ]

    return {
        "clap_top1_extracted": clap_top,
        "clap_top1_rank": clap_rank,
        "panns_top1_extracted": panns_top,
        "panns_top1_rank": panns_rank,
        "clap_ground_truth_rank": clap_gt_rank,
        "panns_ground_truth_rank": panns_gt_rank,
        "source_count_available": len(available),
        "votes_for_existing_label": existing_votes,
        "top_alternative_label": alternative_label,
        "top_alternative_votes": alternative_count,
        "evidence_pattern": pattern,
        "investigation_priority": priority,
        "recommended_action": action,
        "evidence_summary": "; ".join(rationale_parts),
        "proposed_label": "",
        "label_change_authorized": "no",
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write investigation records to CSV with a stable column order."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Load V02 evidence, investigate unresolved cases, and write CSV/JSON reports."""
    parser = argparse.ArgumentParser(
        description="Investigate unresolved CAEVRIS label cases from V02 evidence."
    )
    parser.add_argument("--input-csv", required=True, help="V02 validation CSV")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    if not input_path.is_file():
        parser.error(f"Input CSV does not exist: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))

    unresolved = [
        row for row in source_rows
        if row.get("recommendation") in UNRESOLVED_RECOMMENDATIONS
    ]

    investigated: list[dict[str, Any]] = []
    for row in progress(unresolved):
        evidence = classify_evidence(row)
        investigated.append({
            "review_id": row.get("review_id", ""),
            "audio_file": row.get("audio_file", ""),
            "copied_audio": row.get("copied_audio", ""),
            "ground_truth_original": row.get("ground_truth_original", ""),
            "caevris_prediction": row.get("caevris_prediction", ""),
            "caevris_confidence_raw": row.get("caevris_confidence_raw", ""),
            "clap_top5": row.get("clap_top5", ""),
            "panns_eligible_top10": row.get("panns_eligible_top10", ""),
            "source_top1_votes_original": row.get("source_top1_votes", ""),
            "validation_status_v02": row.get("validation_status", ""),
            "recommendation_v02": row.get("recommendation", ""),
            **evidence,
        })

    priority_order = {"high": 0, "medium": 1, "low": 2}
    investigated.sort(
        key=lambda item: (
            priority_order.get(item["investigation_priority"], 9),
            item["review_id"],
        )
    )

    csv_out = output_dir / "automated_label_investigation_v01.csv"
    json_out = output_dir / "automated_label_investigation_summary_v01.json"
    write_csv(csv_out, investigated)

    pattern_counts = Counter(item["evidence_pattern"] for item in investigated)
    priority_counts = Counter(item["investigation_priority"] for item in investigated)
    summary = {
        "version": "v01",
        "input_samples": len(source_rows),
        "unresolved_samples_investigated": len(investigated),
        "evidence_pattern_counts": dict(pattern_counts),
        "investigation_priority_counts": dict(priority_counts),
        "label_change_authorized": False,
        "source_labels_modified": False,
        "training_data_modified": False,
        "audio_files_opened_or_listened_to": False,
        "method": (
            "Uses only stored V02 top-ranked CAEVRIS, CLAP and eligible PANNs "
            "classes. This is a prioritization aid, not ground-truth verification."
        ),
        "limitations": [
            "CLAP similarities and PANNs scores are not calibrated probabilities.",
            "The three evidence streams are not guaranteed to be statistically independent.",
            "A class agreement does not prove that the ground-truth label is correct.",
            "Taxonomy ambiguity cannot be resolved from model scores alone.",
        ],
        "outputs": {
            "csv": csv_out.name,
            "summary_json": json_out.name,
        },
    }
    json_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nInvestigation completed.")
    print(f"Input samples: {len(source_rows)}")
    print(f"Unresolved samples investigated: {len(investigated)}")
    print(f"Priority counts: {dict(priority_counts)}")
    print(f"Evidence patterns: {dict(pattern_counts)}")
    print(f"CSV: {csv_out}")
    print(f"Summary: {json_out}")
    print("No labels or training data were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

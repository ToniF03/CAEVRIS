#!/usr/bin/env python3
"""
Automated label validation for CAEVRIS environmental audio data.

This script combines:
- the V02.1 automated audio audit CSV,
- the manually completed screening XLSX or CSV,
- CLAP and PANNs class suggestions,
- CAEVRIS predictions,
- manual decisions.

It creates a complete validation report for all audit samples.
It never modifies source labels or training data.

Example:
    uv run python automated_label_validation_v01.py `
        --audit-csv "reports/environmental/audio_review_v01/automated_v02_1/automated_audio_audit_v02_1.csv" `
        --manual-file "reports/environmental/audio_review_v01/caevris_audio_manual_screening_v02_1.xlsx" `
        --output-dir "reports/environmental/audio_review_v01/label_validation_v01"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


VALID_CLASSES = {
    "animal_sound",
    "background_noise",
    "environmental_sound",
    "human_speech",
    "human_vocalization",
    "impact_sound",
    "mechanical_sound",
    "music_sound",
}

MANUAL_DECISIONS = {
    "correct",
    "relabel",
    "model error",
    "taxonomy issue",
    "unclear",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the validation run."""
    parser = argparse.ArgumentParser(
        description="Combine CAEVRIS V02.1 audit evidence and manual screening."
    )
    parser.add_argument("--audit-csv", required=True, type=Path)
    parser.add_argument("--manual-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--minimum-independent-agreement",
        type=int,
        default=2,
        choices=(1, 2),
        help="Number of agreeing independent models required for a candidate.",
    )
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    """Load a CSV file while preserving its original string values."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_manual_file(path: Path) -> list[dict[str, Any]]:
    """Load manual screening decisions from XLSX or CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Manual screening file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv(path)

    if suffix != ".xlsx":
        raise ValueError("Manual file must be .xlsx or .csv.")

    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError(
            "Reading XLSX requires openpyxl. Install it with: uv add openpyxl"
        ) from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet_name = (
        "Manuelles Screening"
        if "Manuelles Screening" in workbook.sheetnames
        else workbook.sheetnames[0]
    )
    sheet = workbook[sheet_name]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() if value is not None else "" for value in next(rows)]
    result = []
    for values in rows:
        if not any(value is not None for value in values):
            continue
        result.append(dict(zip(headers, values)))
    workbook.close()
    return result


def clean_text(value: Any) -> str:
    """Convert optional cell values to clean strings."""
    if value is None:
        return ""
    return str(value).strip()


def normalize_label(value: Any) -> str:
    """Normalize a class label without guessing or mapping synonyms."""
    return clean_text(value).lower()


def parse_json_field(value: Any) -> Any:
    """Parse a JSON-encoded CSV field, returning an empty value on failure."""
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return None


def index_manual_rows(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index manual screening rows by review ID and reject duplicate IDs."""
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        review_id = clean_text(row.get("Review-ID") or row.get("review_id"))
        if not review_id:
            continue
        if review_id in indexed:
            raise ValueError(f"Duplicate manual Review-ID: {review_id}")
        indexed[review_id] = row
    return indexed


def extract_manual_fields(
    row: dict[str, Any] | None,
) -> tuple[str, str, str]:
    """Return normalized manual decision, note, and listened flag."""
    if not row:
        return "", "", ""
    decision = clean_text(
        row.get("Manuelle Entscheidung") or row.get("manual_decision")
    ).lower()
    note = clean_text(row.get("Manuelle Notizen") or row.get("manual_notes"))
    listened = clean_text(row.get("Audio angehört") or row.get("audio_listened"))
    return decision, note, listened


def get_independent_evidence(
    audit_row: dict[str, Any],
) -> tuple[str, str, str]:
    """Extract CLAP and PANNs class suggestions and mapping status."""
    clap_label = normalize_label(audit_row.get("clap_top1"))
    panns_label = normalize_label(audit_row.get("panns_mapped_top1"))
    panns_mapping_status = clean_text(audit_row.get("panns_mapping_status"))
    if clap_label not in VALID_CLASSES:
        clap_label = ""
    if panns_label not in VALID_CLASSES:
        panns_label = ""
    if panns_mapping_status.startswith("dominant_tag_unmapped"):
        panns_label = ""
    return clap_label, panns_label, panns_mapping_status


def classify_sample(
    audit_row: dict[str, Any],
    manual_row: dict[str, Any] | None,
    minimum_independent_agreement: int,
) -> dict[str, Any]:
    """Create a conservative validation decision for one audio sample."""
    review_id = clean_text(audit_row.get("review_id"))
    true_label = normalize_label(audit_row.get("true_label"))
    caevris_label = normalize_label(audit_row.get("predicted_label"))
    clap_label, panns_label, mapping_status = get_independent_evidence(audit_row)
    manual_decision, manual_note, listened = extract_manual_fields(manual_row)

    independent_labels = [label for label in (clap_label, panns_label) if label]
    counts = Counter(independent_labels)
    agreeing_label = ""
    agreeing_models = 0
    if counts:
        agreeing_label, agreeing_models = counts.most_common(1)[0]

    result_label = true_label
    recommendation = "keep_existing_label"
    status = "insufficient_or_mixed_evidence"
    rationale_parts: list[str] = []

    if manual_decision:
        if manual_decision not in MANUAL_DECISIONS:
            status = "manual_decision_unrecognized"
            recommendation = "manual_review_required"
            rationale_parts.append("Manual decision value is not recognized.")
        elif manual_decision == "correct":
            status = "manual_label_confirmed"
            recommendation = "keep_existing_label"
            rationale_parts.append("Manual screening marked the existing label as correct.")
        elif manual_decision == "model error":
            status = "manual_caevris_error"
            recommendation = "keep_existing_label"
            rationale_parts.append("Manual screening marked the CAEVRIS prediction as an error.")
        elif manual_decision == "relabel":
            proposed_label = normalize_label(manual_note)
            if proposed_label not in VALID_CLASSES:
                status = "manual_relabel_target_invalid"
                recommendation = "manual_review_required"
                rationale_parts.append(
                    f"Manual relabel target '{manual_note}' is not one of the eight CAEVRIS classes."
                )
            elif proposed_label == true_label:
                status = "manual_relabel_same_as_existing"
                recommendation = "keep_existing_label"
                rationale_parts.append("Manual relabel target equals the current ground truth.")
            else:
                status = "manual_relabel_candidate"
                recommendation = "manual_label_change_candidate"
                result_label = proposed_label
                rationale_parts.append(
                    "Valid manual relabel proposal found; approval is still required."
                )
        elif manual_decision == "taxonomy issue":
            status = "manual_taxonomy_issue"
            recommendation = "taxonomy_review_required"
            rationale_parts.append("Manual screening identified a taxonomy issue.")
        elif manual_decision == "unclear":
            status = "manual_unclear"
            recommendation = "manual_review_required"
            rationale_parts.append("Manual screening marked the sample as unclear.")
    else:
        if (
            agreeing_models >= minimum_independent_agreement
            and agreeing_label
            and agreeing_label != true_label
        ):
            status = "independent_relabel_candidate"
            recommendation = "candidate_only_no_auto_change"
            result_label = agreeing_label
            rationale_parts.append(
                f"CLAP and PANNs agree on '{agreeing_label}', different from the current label."
            )
        elif (
            agreeing_models >= minimum_independent_agreement
            and agreeing_label == true_label
        ):
            status = "independent_supports_existing_label"
            recommendation = "keep_existing_label"
            rationale_parts.append(
                "CLAP and PANNs agree with the current ground-truth label."
            )
        elif not independent_labels:
            status = "independent_evidence_unavailable"
            recommendation = "keep_existing_label_pending_more_evidence"
            rationale_parts.append("No usable independent class mapping is available.")
        else:
            status = "mixed_or_single_model_evidence"
            recommendation = "keep_existing_label_pending_review"
            rationale_parts.append(
                "Independent models do not provide the required agreement."
            )

    if manual_row and listened.lower() in {"ja", "yes", "true", "1"}:
        rationale_parts.append("Manual audio listening is recorded.")
    elif manual_row and manual_decision:
        rationale_parts.append("Manual decision exists, but listening confirmation is missing.")

    return {
        "review_id": review_id,
        "sample_type": clean_text(audit_row.get("sample_type")),
        "record_id": clean_text(audit_row.get("record_id")),
        "audio_file": clean_text(audit_row.get("copied_audio")),
        "true_label_original": true_label,
        "caevris_prediction": caevris_label,
        "caevris_confidence_raw": clean_text(audit_row.get("confidence")),
        "clap_top1": clap_label,
        "clap_similarity_raw": clean_text(audit_row.get("clap_top1_similarity")),
        "panns_mapped_top1": panns_label,
        "panns_mapped_score_raw": clean_text(audit_row.get("panns_mapped_top1_score")),
        "panns_mapping_status": mapping_status,
        "manual_decision": manual_decision,
        "manual_note": manual_note,
        "manual_audio_listened": listened,
        "independent_agreement_label": agreeing_label,
        "independent_agreement_count": agreeing_models,
        "validation_status": status,
        "recommendation": recommendation,
        "proposed_label": result_label,
        "rationale": " ".join(rationale_parts),
        "source_audit_status": clean_text(audit_row.get("audit_status")),
        "source_review_priority": clean_text(audit_row.get("review_priority")),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write validation rows to a UTF-8 CSV file."""
    if not rows:
        raise ValueError("No validation rows to write.")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build counts and safety notes for the validation report."""
    return {
        "samples": len(rows),
        "validation_status_counts": dict(
            Counter(row["validation_status"] for row in rows)
        ),
        "recommendation_counts": dict(
            Counter(row["recommendation"] for row in rows)
        ),
        "manual_decision_counts": dict(
            Counter(row["manual_decision"] or "not_manually_reviewed" for row in rows)
        ),
        "manual_listening_recorded": sum(
            row["manual_audio_listened"].lower() in {"ja", "yes", "true", "1"}
            for row in rows
        ),
        "proposed_label_changes": sum(
            row["recommendation"] == "manual_label_change_candidate"
            for row in rows
        ),
        "automatic_model_candidates": sum(
            row["recommendation"] == "candidate_only_no_auto_change"
            for row in rows
        ),
        "safety": {
            "source_labels_modified": False,
            "training_data_modified": False,
            "automatic_label_changes_applied": False,
            "note": (
                "All proposed labels are review candidates only. CLAP similarities "
                "and PANNs scores are raw model outputs, not calibrated probabilities."
            ),
        },
    }


def main() -> int:
    """Run the full validation pipeline and write CSV and JSON reports."""
    args = parse_args()
    audit_rows = load_csv(args.audit_csv)
    manual_rows = load_manual_file(args.manual_file)
    manual_index = index_manual_rows(manual_rows)

    audit_ids = [clean_text(row.get("review_id")) for row in audit_rows]
    if len(audit_ids) != len(set(audit_ids)):
        raise ValueError("Duplicate review_id values found in audit CSV.")

    audit_id_set = set(audit_ids)
    unmatched_manual_ids = sorted(set(manual_index) - audit_id_set)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from tqdm import tqdm
        iterator = tqdm(audit_rows, desc="Label validation", unit="sample")
    except ImportError:
        iterator = audit_rows
        print("tqdm not installed; continuing without progress bar.", flush=True)

    results = [
        classify_sample(
            row,
            manual_index.get(clean_text(row.get("review_id"))),
            args.minimum_independent_agreement,
        )
        for row in iterator
    ]

    csv_path = args.output_dir / "automated_label_validation_v01.csv"
    json_path = args.output_dir / "automated_label_validation_summary_v01.json"
    write_csv(csv_path, results)

    summary = build_summary(results)
    summary["input_files"] = {
        "audit_csv": str(args.audit_csv),
        "manual_file": str(args.manual_file),
    }
    summary["unmatched_manual_review_ids"] = unmatched_manual_ids
    summary["minimum_independent_agreement"] = args.minimum_independent_agreement

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nValidation complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nCSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

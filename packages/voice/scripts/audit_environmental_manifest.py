"""Audit a CAEVRIS environmental dataset manifest before training.

The audit checks record identity, audio paths, split isolation, labels,
annotation consistency, license-policy consistency, and stored summary counts.
Warnings do not block training; errors produce a non-zero exit code.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Iterator, TypeVar


_T = TypeVar("_T")


def progress_iter(
    items: Iterable[_T],
    *,
    total: int,
    description: str,
) -> Iterator[_T]:
    """Yield items with a tqdm progress bar or a standard-library fallback."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        started = time.monotonic()
        interval = max(1, total // 20)
        for index, item in enumerate(items, start=1):
            yield item
            if index == 1 or index == total or index % interval == 0:
                elapsed = max(time.monotonic() - started, 1e-9)
                print(
                    f"{description}: {index}/{total} "
                    f"({index / elapsed:.1f} records/s)",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        yield from tqdm(items, total=total, desc=description, unit="record")


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_issue(
    issues: list[dict[str, str]],
    severity: str,
    code: str,
    message: str,
) -> None:
    """Append one structured audit issue."""
    issues.append(
        {"severity": severity, "code": code, "message": message}
    )


def audit_manifest(
    manifest_path: Path,
    *,
    verify_hashes: bool = False,
) -> dict[str, Any]:
    """Audit a dataset manifest and return a machine-readable report."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Manifest field 'records' must be a list.")

    issues: list[dict[str, str]] = []
    record_ids: Counter[str] = Counter()
    audio_paths: Counter[str] = Counter()
    split_group_splits: dict[str, set[str]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    annotation_status_counts: Counter[str] = Counter()
    annotation_records = 0
    missing_audio = 0
    hash_mismatches = 0

    class_map = payload.get("class_map", {})
    allowed_labels = set(class_map.values()) if isinstance(class_map, dict) else set()
    license_policy = payload.get("license_policy", {})
    accepted_licenses = set(license_policy.get("accepted", []))
    excluded_licenses = set(license_policy.get("excluded", []))

    for index, record in enumerate(
        progress_iter(records, total=len(records), description="Manifest audit"),
    ):
        if not isinstance(record, dict):
            add_issue(
                issues, "error", "invalid_record",
                f"Record at index {index} is not an object.",
            )
            continue

        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            add_issue(
                issues, "error", "missing_record_id",
                f"Record at index {index} has no valid record_id.",
            )
        else:
            record_ids[record_id] += 1

        audio_path_value = record.get("audio_path")
        if not isinstance(audio_path_value, str) or not audio_path_value:
            add_issue(
                issues, "error", "missing_audio_path",
                f"Record {record_id or index} has no valid audio_path.",
            )
        else:
            audio_path = Path(audio_path_value)
            normalized_path = str(audio_path.resolve()).casefold()
            audio_paths[normalized_path] += 1
            if not audio_path.is_file():
                missing_audio += 1
                add_issue(
                    issues, "error", "audio_file_missing",
                    f"Audio file does not exist: {audio_path_value}",
                )
            elif verify_hashes and record.get("source_audio_sha256"):
                actual_hash = sha256_file(audio_path)
                if actual_hash.casefold() != str(
                    record["source_audio_sha256"]
                ).casefold():
                    hash_mismatches += 1
                    add_issue(
                        issues, "error", "audio_hash_mismatch",
                        f"SHA-256 mismatch for {audio_path_value}",
                    )

        label = record.get("label")
        if not isinstance(label, str) or not label:
            add_issue(
                issues, "error", "missing_label",
                f"Record {record_id or index} has no valid label.",
            )
        else:
            class_counts[label] += 1
            if allowed_labels and label not in allowed_labels:
                add_issue(
                    issues, "error", "unknown_label",
                    f"Record {record_id or index} uses label '{label}' "
                    "which is absent from class_map.",
                )

        license_name = record.get("license")
        if not isinstance(license_name, str) or not license_name:
            add_issue(
                issues, "error", "missing_license",
                f"Record {record_id or index} has no license.",
            )
        else:
            license_counts[license_name] += 1
            if license_name in excluded_licenses:
                add_issue(
                    issues, "error", "excluded_license_imported",
                    f"Record {record_id or index} uses excluded license "
                    f"'{license_name}'.",
                )
            elif accepted_licenses and not any(
                license_name == accepted
                or license_name.startswith(f"{accepted}-")
                for accepted in accepted_licenses
            ):
                add_issue(
                    issues, "warning", "license_policy_not_documented",
                    f"License '{license_name}' is present in records but "
                    "is not covered by license_policy.accepted.",
                )

            if license_name == "CC-BY-UNSPECIFIED":
                add_issue(
                    issues, "warning", "license_version_unspecified",
                    f"Record {record_id or index} has CC-BY without a "
                    "specified version; review the source license text.",
                )

        split = record.get("split")
        if not isinstance(split, str) or split not in {
            "train", "validation", "test"
        }:
            add_issue(
                issues, "error", "invalid_split",
                f"Record {record_id or index} has invalid split '{split}'.",
            )
        else:
            split_counts[split] += 1

        split_group = record.get("split_group")
        if not isinstance(split_group, str) or not split_group:
            add_issue(
                issues, "error", "missing_split_group",
                f"Record {record_id or index} has no valid split_group.",
            )
        elif isinstance(split, str):
            split_group_splits[split_group].add(split)

        annotation_status = record.get("annotation_status", "not_applicable")
        annotation_status_counts[str(annotation_status)] += 1
        language = record.get("language")
        gender = record.get("speaker_gender")
        if annotation_status == "annotated":
            annotation_records += 1
            if not isinstance(language, str) or not language:
                add_issue(
                    issues, "error", "annotated_record_missing_language",
                    f"Annotated record {record_id or index} has no language.",
                )
            if gender not in {"f", "m"}:
                add_issue(
                    issues, "error", "annotated_record_invalid_gender",
                    f"Annotated record {record_id or index} has invalid "
                    "speaker_gender.",
                )
            if record.get("annotation_source") != "MUSAN_ANNOTATIONS":
                add_issue(
                    issues, "error", "annotation_source_missing",
                    f"Annotated record {record_id or index} has an "
                    "unexpected annotation_source.",
                )
        elif annotation_status == "missing":
            if language is not None or gender is not None:
                add_issue(
                    issues, "error", "missing_annotation_has_values",
                    f"Record {record_id or index} is marked missing but "
                    "contains annotation values.",
                )
        elif annotation_status == "not_applicable":
            if language is not None or gender is not None:
                add_issue(
                    issues, "error", "not_applicable_annotation_has_values",
                    f"Record {record_id or index} is not applicable but "
                    "contains LibriVox annotation values.",
                )
        else:
            add_issue(
                issues, "error", "invalid_annotation_status",
                f"Record {record_id or index} has unknown annotation_status "
                f"'{annotation_status}'.",
            )

    for record_id, count in record_ids.items():
        if count > 1:
            add_issue(
                issues, "error", "duplicate_record_id",
                f"record_id '{record_id}' occurs {count} times.",
            )

    for audio_path, count in audio_paths.items():
        if count > 1:
            add_issue(
                issues, "warning", "duplicate_audio_path",
                f"Audio path '{audio_path}' is referenced {count} times.",
            )

    for group_id, splits in split_group_splits.items():
        if len(splits) > 1:
            add_issue(
                issues, "error", "split_group_leakage",
                f"split_group '{group_id}' occurs in multiple splits: "
                f"{', '.join(sorted(splits))}.",
            )

    stored_counts = payload.get("counts", {})
    if isinstance(stored_counts, dict):
        expected_imported = stored_counts.get("imported")
        if expected_imported is not None and expected_imported != len(records):
            add_issue(
                issues, "error", "imported_count_mismatch",
                f"counts.imported={expected_imported}, but records has "
                f"{len(records)} entries.",
            )

    for field, actual in (
        ("class_counts", dict(sorted(class_counts.items()))),
        ("license_counts", dict(sorted(license_counts.items()))),
        ("split_counts", dict(sorted(split_counts.items()))),
    ):
        stored = payload.get("counts", {}).get(field)
        if stored is not None and stored != actual:
            add_issue(
                issues, "error", f"{field}_mismatch",
                f"Stored {field} does not match counts recomputed from records.",
            )

    report = {
        "manifest": str(manifest_path.resolve()),
        "source_dataset": payload.get("source_dataset"),
        "records_checked": len(records),
        "record_id_unique_count": len(record_ids),
        "audio_paths_unique_count": len(audio_paths),
        "missing_audio_files": missing_audio,
        "hashes_verified": verify_hashes,
        "hash_mismatches": hash_mismatches,
        "class_counts": dict(sorted(class_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "split_group_count": len(split_group_splits),
        "annotation_status_counts": dict(sorted(annotation_status_counts.items())),
        "annotated_records": annotation_records,
        "issue_counts": dict(Counter(
            issue["severity"] for issue in issues
        )),
        "issues": issues,
        "passed": not any(issue["severity"] == "error" for issue in issues),
    }
    return report


def main() -> int:
    """Parse command-line arguments, run the audit, and write its report."""
    parser = argparse.ArgumentParser(
        description="Audit a CAEVRIS environmental dataset manifest."
    )
    parser.add_argument("manifest", type=Path, help="Path to manifest.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report path (defaults beside the manifest).",
    )
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Recompute SHA-256 for every existing audio file.",
    )
    args = parser.parse_args()

    try:
        report = audit_manifest(
            args.manifest,
            verify_hashes=args.verify_hashes,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"AUDIT COULD NOT RUN: {exc}", file=sys.stderr)
        return 2

    output_path = args.output or args.manifest.with_name(
        f"{args.manifest.stem}.audit.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(
        {key: value for key, value in report.items() if key != "issues"},
        indent=2,
        ensure_ascii=False,
    ))
    if report["issues"]:
        print("\nIssues:")
        for issue in report["issues"]:
            print(
                f"[{issue['severity'].upper()}] "
                f"{issue['code']}: {issue['message']}"
            )

    print(f"\nFull report: {output_path.resolve()}")
    if report["passed"]:
        print("AUDIT PASSED (warnings may still need review).")
        return 0

    print("AUDIT FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

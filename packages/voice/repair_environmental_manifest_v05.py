"""Repair V0.5 environmental feature-manifest metadata before the full audit.

The script does not modify feature arrays or record assignments. It repairs only
manifest-level paths and aggregate metadata, after checking the V0.5 split audit.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EXPECTED_SPLITS = {"train": 21586, "validation": 3390, "test": 5187}
EXPECTED_RECORDS = 30163


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def resolve_feature_paths(
    manifest_path: Path,
    records: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Infer the correct feature path base and root from known V0.5 layouts."""
    processed_root = manifest_path.parent.parent
    feature_root = (processed_root / "features-v02" / "features").resolve()

    if not feature_root.is_dir():
        raise FileNotFoundError(f"Feature directory does not exist: {feature_root}")

    first_path = str(records[0].get("feature_path") or "").replace("\\", "/")
    if first_path.startswith("../features-v02/"):
        feature_path_base = manifest_path.parent.resolve()
    elif first_path.startswith("features/"):
        feature_path_base = (processed_root / "features-v02").resolve()
    else:
        candidates = [
            manifest_path.parent.resolve(),
            (processed_root / "features-v02").resolve(),
        ]
        valid_candidates = []
        for base in candidates:
            try:
                for record in records:
                    value = str(record.get("feature_path") or "").strip()
                    if not value:
                        raise ValueError("A record has an empty feature_path.")
                    resolved = (base / value).resolve()
                    resolved.relative_to(feature_root)
                valid_candidates.append(base)
            except (ValueError, OSError):
                continue
        if len(valid_candidates) != 1:
            raise ValueError(
                "Could not unambiguously infer feature_path_base. "
                f"Valid candidates: {valid_candidates}"
            )
        feature_path_base = valid_candidates[0]

    for record in records:
        value = str(record.get("feature_path") or "").strip()
        if not value:
            raise ValueError(f"Empty feature_path in record {record.get('record_id')!r}.")
        resolved = (feature_path_base / value).resolve()
        try:
            resolved.relative_to(feature_root)
        except ValueError as exc:
            raise ValueError(
                f"Feature path escapes feature_root for record "
                f"{record.get('record_id')!r}: {resolved}"
            ) from exc

    return feature_path_base, feature_root


def audit_records(
    records: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    """Recompute class and split counts and reject split leakage."""
    class_counts = Counter()
    split_counts = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)

    for record in records:
        record_id = record.get("record_id")
        label = str(record.get("label") or "").strip()
        split = str(record.get("split") or "").strip()
        group = str(record.get("split_group") or "").strip()
        audio_hash = str(record.get("source_audio_sha256") or "").strip().lower()

        if not label or split not in EXPECTED_SPLITS or not group:
            raise ValueError(
                f"Invalid label/split/split_group in record {record_id!r}."
            )

        class_counts[label] += 1
        split_counts[split] += 1
        group_splits[group].add(split)
        if audio_hash:
            hash_splits[audio_hash].add(split)

    leaking_groups = [key for key, splits in group_splits.items() if len(splits) > 1]
    leaking_hashes = [key for key, splits in hash_splits.items() if len(splits) > 1]
    if leaking_groups:
        raise ValueError(f"Found {len(leaking_groups)} split_group leakage groups.")
    if leaking_hashes:
        raise ValueError(f"Found {len(leaking_hashes)} source audio hash leakage groups.")

    return dict(sorted(class_counts.items())), dict(sorted(split_counts.items()))


def repair_manifest(manifest_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Repair metadata after validating records against the V0.5 split audit."""
    manifest_path = manifest_path.resolve()
    payload = load_json(manifest_path)
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Feature manifest has no non-empty records list.")

    split_audit_path = manifest_path.parent / "split_audit_v05.json"
    if not split_audit_path.is_file():
        raise FileNotFoundError(f"V0.5 split audit not found: {split_audit_path}")
    split_audit = load_json(split_audit_path)

    if split_audit.get("status") != "ok":
        raise ValueError("split_audit_v05.json does not report status='ok'.")
    if split_audit.get("leaking_group_count") != 0:
        raise ValueError("V0.5 split audit reports split-group leakage.")
    if split_audit.get("leaking_hash_count") != 0:
        raise ValueError("V0.5 split audit reports audio-hash leakage.")
    if len(records) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, found {len(records)}."
        )

    class_counts, split_counts = audit_records(records)
    audited_splits = split_audit.get("split_counts")
    if split_counts != EXPECTED_SPLITS or split_counts != audited_splits:
        raise ValueError(
            "Record split counts do not match the V0.5 split audit: "
            f"records={split_counts}, audit={audited_splits}."
        )

    feature_path_base, feature_root = resolve_feature_paths(manifest_path, records)

    payload["feature_path_base"] = str(feature_path_base)
    payload["feature_root"] = str(feature_root)
    payload["record_count"] = len(records)
    payload["class_counts"] = class_counts
    payload["split_counts"] = split_counts
    payload["split_manifest"] = str(
        (manifest_path.parent / "dataset_manifest_v05.json").resolve()
    )

    summary = {
        "manifest": str(manifest_path),
        "records": len(records),
        "class_counts": class_counts,
        "split_counts": split_counts,
        "feature_path_base": str(feature_path_base),
        "feature_root": str(feature_root),
        "source_manifest_preserved": payload.get("source_manifest"),
        "split_manifest": payload["split_manifest"],
        "dry_run": dry_run,
    }

    if not dry_run:
        backup_path = manifest_path.with_suffix(manifest_path.suffix + ".bak")
        if backup_path.exists():
            raise FileExistsError(
                f"Backup already exists; refusing to overwrite it: {backup_path}"
            )
        shutil.copy2(manifest_path, backup_path)
        temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(manifest_path)
        summary["backup"] = str(backup_path)

    return summary


def main() -> int:
    """Parse command-line arguments and repair the V0.5 feature manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        nargs="?",
        default="datasets/environmental/processed/split-v05/feature_manifest_v05.json",
        help="Path to feature_manifest_v05.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and show changes without writing the manifest.",
    )
    args = parser.parse_args()

    summary = repair_manifest(Path(args.manifest), dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

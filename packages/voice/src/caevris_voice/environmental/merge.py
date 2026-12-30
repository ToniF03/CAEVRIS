"""Merge audited FSD50K, ESC-50, and MUSAN manifests into one training manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from caevris_voice.environmental.dataset import VALID_LABELS


def _read_manifest(path: Path) -> dict[str, Any]:
    """Read one normalized manifest and validate its basic structure."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Manifest has no records list: {path}")
    return payload


def _file_sha256(path: Path) -> str:
    """Calculate SHA-256 incrementally to avoid loading audio into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_record_key(item: dict[str, Any]) -> tuple[str, str, str]:
    """Return a stable ordering key for choosing one duplicate representative."""
    return (
        str(item["source_dataset"]),
        str(item["record"].get("record_id", "")),
        str(item["record"].get("audio_path", "")),
    )


def merge_manifests(
    fsd50k_manifest: str | Path,
    esc50_manifest: str | Path,
    musan_manifest: str | Path,
    output_manifest: str | Path,
    *,
    audit_report: str | Path | None = None,
) -> dict[str, Any]:
    """Merge audited sources, quarantine conflicting-label hashes, and enforce split isolation."""
    input_paths = {
        "FSD50K": Path(fsd50k_manifest).resolve(),
        "ESC-50": Path(esc50_manifest).resolve(),
        "MUSAN": Path(musan_manifest).resolve(),
    }
    if audit_report is not None:
        audit = json.loads(Path(audit_report).read_text(encoding="utf-8"))
        if audit.get("status") != "ok":
            raise ValueError("License audit is not clean; refusing to merge manifests.")

    records_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_record_ids: set[str] = set()

    # Validate every input record before making any deduplication decision.
    for source_name, manifest_path in input_paths.items():
        payload = _read_manifest(manifest_path)
        for raw in payload["records"]:
            record = dict(raw)
            record_id = str(record.get("record_id", ""))
            label = str(record.get("label", ""))
            split = str(record.get("split", ""))
            audio_value = record.get("audio_path")
            if not record_id or not audio_value:
                raise ValueError(f"{source_name}: record is missing record_id/audio_path.")
            if record_id in seen_record_ids:
                raise ValueError(f"Duplicate record_id across sources: {record_id}.")
            seen_record_ids.add(record_id)
            if label not in VALID_LABELS:
                raise ValueError(f"{source_name}: unsupported label {label!r} in {record_id}.")
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"{source_name}: invalid split {split!r} in {record_id}.")
            if not record.get("license"):
                raise ValueError(f"{source_name}: missing license in {record_id}.")

            audio_path = Path(str(audio_value)).resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file missing for {record_id}: {audio_path}")
            actual_hash = _file_sha256(audio_path)
            declared_hash = record.get("source_audio_sha256")
            if declared_hash and declared_hash != actual_hash:
                raise ValueError(f"SHA-256 mismatch for {record_id}.")
            record["source_audio_sha256"] = actual_hash
            record["audio_path"] = str(audio_path)
            source_dataset = str(record.get("source_dataset") or source_name)
            record["source_dataset"] = source_dataset
            records_by_hash[actual_hash].append({
                "record": record,
                "source_dataset": source_dataset,
                "source_name": source_name,
                "label": label,
                "split": split,
            })

    merged: list[dict[str, Any]] = []
    groups: dict[str, set[str]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    duplicate_records: list[dict[str, Any]] = []
    quarantined_conflicts: list[dict[str, Any]] = []

    for audio_hash, items in sorted(records_by_hash.items()):
        labels = sorted({item["label"] for item in items})
        if len(labels) > 1:
            quarantined_conflicts.append({
                "sha256": audio_hash,
                "reason": "conflicting_labels_for_identical_audio",
                "labels": labels,
                "records": [
                    {
                        "record_id": item["record"]["record_id"],
                        "label": item["label"],
                        "source_dataset": item["source_dataset"],
                        "source_name": item["source_name"],
                        "source_dataset_id": item["record"].get("source_dataset_id"),
                        "source_labels": item["record"].get("source_labels", []),
                        "split": item["split"],
                        "split_group": item["record"].get("split_group"),
                        "license": item["record"].get("license"),
                        "attribution": item["record"].get("attribution"),
                        "audio_path": item["record"]["audio_path"],
                    }
                    for item in sorted(items, key=_canonical_record_key)
                ],
            })
            continue

        splits = sorted({item["split"] for item in items})
        if len(splits) > 1:
            descriptions = [
                f'{item["record"]["record_id"]} ({item["split"]})'
                for item in sorted(items, key=_canonical_record_key)
            ]
            raise ValueError(
                "Identical audio crosses splits: " + " vs ".join(descriptions) + "."
            )

        ordered = sorted(items, key=_canonical_record_key)
        canonical = ordered[0]
        canonical_record = dict(canonical["record"])
        canonical_record["source_dataset"] = canonical["source_dataset"]
        original_group = str(
            canonical_record.get("split_group")
            or canonical_record.get("session_id")
            or canonical_record["record_id"]
        )
        namespaced_group = f'{canonical["source_dataset"]}::{original_group}'
        canonical_record["source_split_group"] = original_group
        canonical_record["split_group"] = namespaced_group
        canonical_record["review_status"] = "confirmed_by_dataset"

        groups[namespaced_group].add(canonical["split"])
        merged.append(canonical_record)
        class_counts[canonical["label"]] += 1
        split_counts[canonical["split"]] += 1
        source_counts[canonical["source_dataset"]] += 1

        for duplicate in ordered[1:]:
            duplicate_records.append({
                "sha256": audio_hash,
                "record_id": duplicate["record"]["record_id"],
                "duplicate_of": canonical_record["record_id"],
                "source_dataset": duplicate["source_dataset"],
                "label": duplicate["label"],
                "split": duplicate["split"],
            })

    leaking_groups = {
        group: sorted(splits) for group, splits in groups.items() if len(splits) != 1
    }
    if leaking_groups:
        raise ValueError(f"Split leakage detected: {list(leaking_groups.items())[:10]}")

    output = Path(output_manifest).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 2,
        "dataset_name": "CAEVRIS Environmental Dataset V0.4",
        "taxonomy": sorted(VALID_LABELS),
        "sources": {name: str(path) for name, path in input_paths.items()},
        "source_counts": dict(sorted(source_counts.items())),
        "class_counts": {label: class_counts.get(label, 0) for label in sorted(VALID_LABELS)},
        "split_counts": dict(sorted(split_counts.items())),
        "record_count": len(merged),
        "split_group_count": len(groups),
        "duplicate_audio_count": len(duplicate_records),
        "duplicates_removed": len(duplicate_records),
        "duplicates": duplicate_records[:500],
        "conflicting_hash_group_count": len(quarantined_conflicts),
        "quarantined_record_count": sum(
            len(group["records"]) for group in quarantined_conflicts
        ),
        "quarantined_conflicts": quarantined_conflicts,
        "split_policy": (
            "Preserve each source's precomputed split; namespace source split groups; "
            "reject any non-quarantined hash or group crossing train/validation/test."
        ),
        "duplicate_policy": (
            "Identical audio with conflicting labels is quarantined as a whole hash group. "
            "Identical audio with the same label and split keeps one deterministic "
            "canonical record; duplicates are recorded in the report."
        ),
        "license_policy": (
            "Source license and attribution fields are preserved per retained record. "
            "ESC-50 remains noncommercial-only."
        ),
        "records": merged,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "output": str(output),
        "records": len(merged),
        "groups": len(groups),
        "classes": dict(sorted(class_counts.items())),
        "splits": dict(sorted(split_counts.items())),
        "duplicates_removed": len(duplicate_records),
        "conflicting_hash_groups_quarantined": len(quarantined_conflicts),
        "records_quarantined": report["quarantined_record_count"],
        "sources": dict(sorted(source_counts.items())),
    }


def main() -> int:
    """Parse input manifests and create the merged external dataset manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsd50k", type=Path, required=True)
    parser.add_argument("--esc50", type=Path, required=True)
    parser.add_argument("--musan", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/environmental/processed/combined-v04/dataset_manifest.json"),
    )
    args = parser.parse_args()
    summary = merge_manifests(
        args.fsd50k, args.esc50, args.musan, args.output,
        audit_report=args.audit_report,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

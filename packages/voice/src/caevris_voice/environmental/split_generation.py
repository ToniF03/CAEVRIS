"""Create reproducible environmental split manifests without re-extracting features."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def _key(record: dict[str, Any]) -> str:
    """Build a file-level MUSAN group key scoped to its subsource."""
    subsource = str(record.get("source_subsource") or "").strip()
    source_id = str(record.get("source_dataset_id") or "").strip()
    if not subsource or not source_id:
        raise ValueError(f'MUSAN record {record.get("record_id")} lacks source identifiers.')
    return f"MUSAN::{subsource}::{source_id}"


def _stable_number(seed: int, value: str) -> int:
    """Return a stable integer ordering key for deterministic assignments."""
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _assign(records: list[dict[str, Any]], seed: int) -> dict[str, str]:
    """Assign each unique MUSAN source file to a split, stratified by class."""
    by_label: dict[str, list[str]] = defaultdict(list)
    key_labels: dict[str, str] = {}
    for record in records:
        label = str(record["label"])
        key = _key(record)
        previous_label = key_labels.get(key)
        if previous_label is not None:
            raise ValueError(
                f"MUSAN source group {key!r} occurs more than once "
                f"(labels: {previous_label!r}, {label!r})."
            )
        key_labels[key] = label
        by_label[label].append(key)
    assignments: dict[str, str] = {}
    for label, keys in sorted(by_label.items()):
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate MUSAN source file identifier in class {label}.")
        ordered = sorted(keys, key=lambda key: (_stable_number(seed, f"{label}:{key}"), key))
        total = len(ordered)
        targets = {split: RATIOS[split] * total for split in SPLITS}
        counts = {split: 0 for split in SPLITS}
        for key in ordered:
            selected = max(
                SPLITS,
                key=lambda split: (targets[split] - counts[split], -SPLITS.index(split)),
            )
            assignments[key] = selected
            counts[selected] += 1
    return assignments



def _refresh_manifest_metadata(payload: dict[str, Any]) -> None:
    """Recompute aggregate manifest metadata from its current records."""
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Manifest has no records list.")

    class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    groups: set[str] = set()
    for index, record in enumerate(records):
        label = str(record.get("label") or "").strip()
        split = str(record.get("split") or "").strip()
        group = str(record.get("split_group") or "").strip()
        if not label:
            raise ValueError(f"Record at index {index} has no label.")
        if split not in SPLITS:
            raise ValueError(f"Record {record.get('record_id', index)!r} has invalid split {split!r}.")
        if not group:
            raise ValueError(f"Record {record.get('record_id', index)!r} has no split_group.")
        class_counts[label] += 1
        split_counts[split] += 1
        groups.add(group)

    payload["record_count"] = len(records)
    payload["class_counts"] = dict(sorted(class_counts.items()))
    payload["split_counts"] = dict(sorted(split_counts.items()))
    payload["split_group_count"] = len(groups)

def _read(path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object."""
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Invalid manifest: {path}")
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON manifest atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def create_split_generation(
    dataset_manifest_path: str | Path,
    feature_manifest_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Write V0.5 source and feature manifests with file-level MUSAN splits."""
    source = _read(dataset_manifest_path)
    features = _read(feature_manifest_path)
    source_records = source["records"]
    feature_records = features["records"]
    source_ids = [str(record["record_id"]) for record in source_records]
    feature_ids = [str(record["record_id"]) for record in feature_records]
    if len(source_ids) != len(set(source_ids)) or len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Duplicate record_id found.")
    if set(source_ids) != set(feature_ids):
        raise ValueError("Source and feature manifest record IDs differ.")

    musan = [r for r in source_records if str(r.get("source_dataset", "")).upper() == "MUSAN"]
    assignments = _assign(musan, seed)
    new_source = json.loads(json.dumps(source))
    new_features = json.loads(json.dumps(features))
    source_by_id = {str(r["record_id"]): r for r in source_records}

    for record in new_source["records"]:
        if str(record.get("source_dataset", "")).upper() == "MUSAN":
            group = _key(record)
            record["original_split"] = record.get("split")
            record["split"] = assignments[group]
            record["split_group"] = group

    for record in new_features["records"]:
        source_record = source_by_id[str(record["record_id"])]
        if str(source_record.get("source_dataset", "")).upper() == "MUSAN":
            group = _key(source_record)
            record["original_split"] = record.get("split")
            record["split"] = assignments[group]
            record["split_group"] = group

    output = Path(output_dir)
    source_out = output / "dataset_manifest_v05.json"
    feature_out = output / "feature_manifest_v05.json"

    # Refresh aggregate metadata after per-record split assignments have changed.
    _refresh_manifest_metadata(new_source)
    _refresh_manifest_metadata(new_features)

    # Keep feature files in place; store their common containing directory as a trust boundary.
    feature_manifest_parent = Path(feature_manifest_path).resolve().parent
    resolved_feature_paths = [
        (feature_manifest_parent / str(record.get("feature_path") or "")).resolve()
        for record in new_features["records"]
        if str(record.get("feature_path") or "").strip()
    ]
    if not resolved_feature_paths:
        raise ValueError("Feature manifest contains no feature paths.")
    import os
    common_root = Path(os.path.commonpath([str(path) for path in resolved_feature_paths]))
    if common_root.is_file():
        common_root = common_root.parent
    new_features["feature_root"] = str(common_root.resolve())
    # Feature paths remain relative to the original V0.2 feature manifest directory.
    new_features["feature_path_base"] = str(feature_manifest_parent.resolve())
    new_features["source_manifest"] = str(source_out.resolve())

    _write(source_out, new_source)
    _write(feature_out, new_features)

    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    group_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    for record in new_source["records"]:
        label, split = str(record["label"]), str(record["split"])
        class_counts[label][split] += 1
        split_counts[split] += 1
        group_splits[str(record.get("split_group") or record["record_id"])].add(split)
        digest = record.get("source_audio_sha256")
        if digest:
            hash_splits[str(digest)].add(split)

    leaking_groups = sum(len(splits) > 1 for splits in group_splits.values())
    leaking_hashes = sum(len(splits) > 1 for splits in hash_splits.values())
    missing = {
        split: sorted(label for label, counts in class_counts.items() if counts[split] == 0)
        for split in SPLITS
    }
    report = {
        "schema_version": 1,
        "seed": seed,
        "musan_policy": "one group per source_subsource + source_dataset_id",
        "other_sources_policy": "preserve existing split and split_group",
        "speaker_independence_guaranteed": False,
        "records": len(source_records),
        "musan_records_reassigned": len(musan),
        "musan_file_groups": len(assignments),
        "split_counts": dict(sorted(split_counts.items())),
        "class_split_counts": {
            label: {split: counts[split] for split in SPLITS}
            for label, counts in sorted(class_counts.items())
        },
        "missing_classes_by_split": missing,
        "leaking_group_count": leaking_groups,
        "leaking_hash_count": leaking_hashes,
        "source_manifest": str(source_out.resolve()),
        "feature_manifest": str(feature_out.resolve()),
        "status": "ok" if not leaking_groups and not leaking_hashes and all(not x for x in missing.values()) else "failed",
    }
    _write(output / "split_audit_v05.json", report)
    return report

"""Build leakage-safe NumPy feature datasets from reviewed manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import load_reviewed_records, validate_class_coverage
from .features import LogMelConfig, extract_log_mel, read_pcm16_mono
from caevris_voice.audio.resampling import resample_audio


def _group_splits(group_ids: list[str], seed: int) -> dict[str, str]:
    """Assign whole local recording groups to train, validation, or test.

    Fewer than three independent groups remain unassigned. A single session is
    never divided into artificial partitions just to make training possible.
    """
    unique_groups = sorted(set(group_ids))
    if len(unique_groups) < 3:
        return {group: "unassigned" for group in unique_groups}
    rng = np.random.default_rng(seed)
    shuffled = list(np.asarray(unique_groups, dtype=object)[rng.permutation(len(unique_groups))])
    split_map: dict[str, str] = {}
    for index, group in enumerate(shuffled):
        fraction = (index + 0.5) / len(shuffled)
        split = "train" if fraction < 0.70 else "validation" if fraction < 0.85 else "test"
        split_map[str(group)] = split
    for split, group in zip(("train", "validation", "test"), shuffled[:3], strict=True):
        split_map[str(group)] = split
    return split_map


def _resolve_group_splits(records, seed: int) -> dict[str, str]:
    """Preserve explicit external splits and assign only local recording groups."""
    explicit: dict[str, str] = {}
    local_groups: list[str] = []
    explicit_groups: set[str] = set()
    for record in records:
        group = record.split_group
        if record.split in {"train", "validation", "test"}:
            previous = explicit.setdefault(group, record.split)
            if previous != record.split:
                raise ValueError(
                    f"Split leakage: group {group!r} appears in "
                    f"{previous!r} and {record.split!r}."
                )
            explicit_groups.add(group)
        else:
            local_groups.append(group)

    mixed_groups = explicit_groups.intersection(local_groups)
    if mixed_groups:
        raise ValueError(
            "A recording group mixes explicit and implicit split metadata: "
            f"{sorted(mixed_groups)[:5]}"
        )
    local_splits = _group_splits(local_groups, seed)
    return {**explicit, **local_splits}


def build_feature_dataset(
    manifest_paths: list[str | Path],
    output_dir: str | Path,
    *,
    config: LogMelConfig | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract log-Mel features and combine external and local reviewed sources.

    External records keep their uploader-disjoint split. Local records are
    split by recording session; fewer than three local sessions are marked
    ``unassigned`` and cannot be used for model evaluation.
    """
    settings = config or LogMelConfig()
    settings.validate()
    records = []
    for manifest_path in manifest_paths:
        records.extend(load_reviewed_records(manifest_path))
    if not records:
        raise ValueError(
            "No manually confirmed records found. Review labels first; "
            "unreviewed clips are never included in training features."
        )

    split_by_group = _resolve_group_splits(records, seed)
    destination = Path(output_dir)
    feature_dir = destination / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    index_records = []
    seen_ids: set[str] = set()
    for record in records:
        if record.record_id in seen_ids:
            raise ValueError(f"Duplicate record_id across input manifests: {record.record_id!r}")
        seen_ids.add(record.record_id)
        audio, source_rate = read_pcm16_mono(record.audio_path)
        if source_rate != settings.sample_rate:
            audio = resample_audio(audio, source_rate, settings.sample_rate)
        features = extract_log_mel(audio, settings)
        digest = hashlib.sha256(record.audio_path.read_bytes()).hexdigest()
        output_name = f"{digest[:20]}.npy"
        np.save(feature_dir / output_name, features, allow_pickle=False)
        index_records.append({
            "record_id": record.record_id,
            "label": record.label,
            "feature_path": f"features/{output_name}",
            "source_audio": str(record.audio_path),
            "source_audio_sha256": digest,
            "sample_rate": source_rate,
            "session_id": record.session_id,
            "split_group": record.split_group,
            "split": split_by_group[record.split_group],
            "start_sample": record.start_sample,
            "end_sample": record.end_sample,
            "source_dataset": record.source_dataset,
            "license": record.license,
            "attribution": record.attribution,
            "feature_shape": list(features.shape),
        })

    split_counts = {
        split: sum(item["split"] == split for item in index_records)
        for split in ("train", "validation", "test", "unassigned")
    }
    class_counts_by_split = {
        split: {
            label: sum(
                item["split"] == split and item["label"] == label
                for item in index_records
            )
            for label in sorted(validate_class_coverage(records))
        }
        for split in ("train", "validation", "test", "unassigned")
    }
    index = {
        "schema_version": 2,
        "feature_type": "log_mel_power",
        "config": {
            field: getattr(settings, field)
            for field in settings.__dataclass_fields__
        },
        "seed": seed,
        "record_count": len(index_records),
        "class_counts": validate_class_coverage(records),
        "class_counts_by_split": class_counts_by_split,
        "split_counts": split_counts,
        "split_group_count": len(set(record.split_group for record in records)),
        "split_group_policy": (
            "External explicit uploader-disjoint splits are preserved. Local "
            "recording groups are deterministically split as whole groups; "
            "fewer than three local groups remain unassigned."
        ),
        "records": index_records,
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "feature_manifest.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "records": len(index_records),
        "groups": index["split_group_count"],
        "features": len(index_records),
        "split_counts": split_counts,
        "class_counts": index["class_counts"],
    }

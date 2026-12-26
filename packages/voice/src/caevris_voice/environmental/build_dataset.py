"""Build leakage-safe NumPy feature datasets from manually reviewed manifests."""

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
    """Assign whole recording groups to train, validation, or test partitions."""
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
    # Ensure all three partitions exist when there are at least three groups.
    required = ("train", "validation", "test")
    for split, group in zip(required, shuffled[:3]):
        split_map[str(group)] = split
    return split_map


def build_feature_dataset(
    manifest_paths: list[str | Path],
    output_dir: str | Path,
    *,
    config: LogMelConfig | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract log-Mel features for confirmed labels and write a dataset index."""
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

    groups = [record.split_group for record in records]
    explicit_splits = [record.split for record in records]
    has_explicit = [split in {"train", "validation", "test"} for split in explicit_splits]
    if any(has_explicit) and not all(has_explicit):
        raise ValueError(
            "Cannot mix records with official splits and records without splits in one build. "
            "Build external and local datasets separately first."
        )
    if all(has_explicit):
        split_by_group = {}
        for record in records:
            previous = split_by_group.setdefault(record.split_group, record.split)
            if previous != record.split:
                raise ValueError(
                    f"Split leakage: group {record.split_group!r} appears in "
                    f"{previous!r} and {record.split!r}."
                )
    else:
        split_by_group = _group_splits(groups, seed)
    destination = Path(output_dir)
    feature_dir = destination / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    index_records = []
    for record in records:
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

    index = {
        "schema_version": 1,
        "feature_type": "log_mel_power",
        "config": settings.__dict__ if hasattr(settings, "__dict__") else {
            field: getattr(settings, field)
            for field in settings.__dataclass_fields__
        },
        "seed": seed,
        "record_count": len(index_records),
        "class_counts": validate_class_coverage(records),
        "split_group_count": len(set(groups)),
        "split_group_policy": "All clips from one recording group stay in one partition.",
        "records": index_records,
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "feature_manifest.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "records": len(index_records),
        "groups": len(set(groups)),
        "features": len(index_records),
    }

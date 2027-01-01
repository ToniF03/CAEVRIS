"""Regression tests for V0.5 split generation and feature manifest auditing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caevris_voice.environmental.split_generation import (
    _assign,
    _refresh_manifest_metadata,
)
from caevris_voice.environmental.features_dataset import (
    FEATURE_SHAPE,
    audit_features,
    sha256_file,
)


def _musan_record(record_id: str, source_id: str, label: str) -> dict:
    """Build a minimal MUSAN record for split assignment tests."""
    return {
        "record_id": record_id,
        "source_subsource": "librivox",
        "source_dataset_id": source_id,
        "label": label,
    }


def test_assign_rejects_duplicate_group_with_same_label() -> None:
    """A MUSAN source-file group must occur only once."""
    records = [
        _musan_record("r1", "speech-librivox-0001", "human_speech"),
        _musan_record("r2", "speech-librivox-0001", "human_speech"),
    ]
    with pytest.raises(ValueError, match="occurs more than once"):
        _assign(records, seed=7)


def test_assign_rejects_duplicate_group_across_labels() -> None:
    """A source-file group cannot be silently overwritten by another label."""
    records = [
        _musan_record("r1", "speech-librivox-0001", "human_speech"),
        _musan_record("r2", "speech-librivox-0001", "music_sound"),
    ]
    with pytest.raises(ValueError, match="occurs more than once"):
        _assign(records, seed=7)


def test_assign_accepts_distinct_groups() -> None:
    """Distinct source-file groups receive deterministic split assignments."""
    records = [
        _musan_record("r1", "speech-librivox-0001", "human_speech"),
        _musan_record("r2", "speech-librivox-0002", "human_speech"),
        _musan_record("r3", "speech-librivox-0003", "human_speech"),
    ]
    first = _assign(records, seed=7)
    second = _assign(records, seed=7)
    assert first == second
    assert len(first) == 3


def test_refresh_manifest_metadata_recomputes_counts() -> None:
    """Summary metadata is refreshed from updated record-level splits."""
    payload = {
        "records": [
            {"record_id": "a", "label": "human_speech", "split": "train", "split_group": "g1"},
            {"record_id": "b", "label": "music_sound", "split": "test", "split_group": "g2"},
        ],
        "record_count": 999,
        "split_counts": {"train": 999},
    }
    _refresh_manifest_metadata(payload)
    assert payload["record_count"] == 2
    assert payload["class_counts"] == {"human_speech": 1, "music_sound": 1}
    assert payload["split_counts"] == {"test": 1, "train": 1}
    assert payload["split_group_count"] == 2


def test_audit_rejects_missing_split_group_and_stale_metadata(tmp_path: Path) -> None:
    """Audit fails closed when group isolation or manifest summaries are incomplete."""
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    feature_path = feature_dir / "sample.npy"
    np.save(feature_path, np.zeros(FEATURE_SHAPE, dtype=np.float32), allow_pickle=False)
    payload = {
        "taxonomy": ["human_speech"],
        "record_count": 99,
        "failed_count": 0,
        "class_counts": {"human_speech": 99},
        "split_counts": {"train": 99},
        "records": [{
            "record_id": "sample",
            "feature_path": "features/sample.npy",
            "feature_sha256": sha256_file(feature_path),
            "label": "human_speech",
            "split": "train",
            "split_group": "",
        }],
    }
    manifest = tmp_path / "feature_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_features(manifest)
    assert report["status"] == "failed"
    assert any("Missing split_group" in item["error"] for item in report["errors"])
    assert any("__manifest_record_count__" == item["record_id"] for item in report["errors"])


def test_audit_resolves_relocated_manifest_paths_with_explicit_roots(tmp_path: Path) -> None:
    """A relocated manifest resolves paths from feature_path_base within feature_root."""
    feature_base = tmp_path / "processed" / "features-v02"
    feature_root = feature_base / "features"
    manifest_dir = tmp_path / "processed" / "split-v05"
    feature_root.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)
    records = []
    for split in ("train", "validation", "test"):
        filename = f"sample-{split}.npy"
        feature_path = feature_root / filename
        np.save(feature_path, np.zeros(FEATURE_SHAPE, dtype=np.float32), allow_pickle=False)
        records.append({
            "record_id": f"sample-{split}",
            "feature_path": f"features/{filename}",
            "feature_sha256": sha256_file(feature_path),
            "label": "human_speech",
            "split": split,
            "split_group": f"group-{split}",
        })
    payload = {
        "taxonomy": ["human_speech"],
        "feature_root": str(feature_root),
        "feature_path_base": str(feature_base),
        "record_count": len(records),
        "failed_count": 0,
        "class_counts": {"human_speech": 3},
        "split_counts": {"train": 1, "validation": 1, "test": 1},
        "records": records,
    }
    manifest = manifest_dir / "feature_manifest_v05.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_features(manifest)
    assert report["status"] == "ok"
    assert report["valid_records"] == 3
    assert report["feature_root"] == str(feature_root.resolve())

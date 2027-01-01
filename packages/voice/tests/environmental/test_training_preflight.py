"""Regression tests for environmental training preflight and path resolution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caevris_voice.environmental import train_v03


def test_preflight_stops_when_feature_audit_fails(monkeypatch, tmp_path: Path) -> None:
    """A failed audit must prevent the training pipeline from continuing."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": []}), encoding="utf-8")
    monkeypatch.setattr(
        train_v03, "audit_features",
        lambda _: {"status": "failed", "error_count": 1,
                   "errors": [{"record_id": "bad", "error": "broken feature"}]},
    )
    with pytest.raises(ValueError, match="training was not started"):
        train_v03.run_training_preflight(manifest)


def test_dataset_uses_explicit_feature_path_base(tmp_path: Path) -> None:
    """Relocated manifests must load features from their configured base/root."""
    from caevris_voice.environmental.train_v03 import LogMelDataset

    feature_root = tmp_path / "features-v02" / "features"
    feature_root.mkdir(parents=True)
    np.save(feature_root / "sample.npy", np.zeros((198, 64), dtype=np.float32))
    manifest_dir = tmp_path / "split-v05"
    manifest_dir.mkdir()
    manifest = manifest_dir / "feature_manifest_v05.json"
    manifest.write_text(json.dumps({
        "feature_path_base": str(manifest_dir),
        "feature_root": str(feature_root),
        "records": [{
            "record_id": "sample", "feature_path": "../features-v02/features/sample.npy",
            "label": "animal_sound", "split": "train"
        }]
    }), encoding="utf-8")
    dataset = LogMelDataset(manifest, "train", ["animal_sound"])
    tensor, label = dataset[0]
    assert tuple(tensor.shape) == (1, 198, 64)
    assert label == 0

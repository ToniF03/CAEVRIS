"""Tests for the environmental error-analysis dataset and report helpers."""
from __future__ import annotations

import json

import numpy as np
import pytest

from caevris_voice.environmental.error_analysis import (
    ErrorAnalysisDataset,
    load_source_metadata,
    sha256_file,
)


def test_dataset_selects_test_records_and_loads_feature(tmp_path):
    """Load only test samples and preserve their class mapping."""
    feature = tmp_path / "sample.npy"
    np.save(feature, np.zeros((198, 64), dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "records": [
            {"record_id": "train", "split": "train", "label": "animal_sound", "feature_path": "sample.npy"},
            {"record_id": "test", "split": "test", "label": "animal_sound", "feature_path": "sample.npy"},
        ]
    }), encoding="utf-8")
    dataset = ErrorAnalysisDataset(manifest, ["animal_sound", "music_sound"])
    assert len(dataset) == 1
    tensor, target = dataset[0]
    assert tuple(tensor.shape) == (1, 198, 64)
    assert target == 0


def test_dataset_rejects_missing_feature(tmp_path):
    """Raise a useful error when a referenced feature is absent."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "records": [{"record_id": "missing", "split": "test", "label": "animal_sound", "feature_path": "missing.npy"}]
    }), encoding="utf-8")
    dataset = ErrorAnalysisDataset(manifest, ["animal_sound", "music_sound"])
    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_sha256_file(tmp_path):
    """Return a stable SHA-256 digest for a file."""
    path = tmp_path / "data.bin"
    path.write_bytes(b"caevris")
    assert len(sha256_file(path)) == 64



def test_source_metadata_join_preserves_original_labels(tmp_path):
    """Index original manifest metadata by record_id for later error analysis."""
    source = tmp_path / "source.json"
    source.write_text(json.dumps({
        "records": [{
            "record_id": "sample-001",
            "source_dataset": "FSD50K",
            "source_subsource": "dev",
            "source_labels": ["Engine", "Vehicle"],
        }]
    }), encoding="utf-8")
    metadata = load_source_metadata(source)
    assert metadata["sample-001"]["source_labels"] == ["Engine", "Vehicle"]
    assert metadata["sample-001"]["source_subsource"] == "dev"


def test_source_metadata_rejects_duplicate_ids(tmp_path):
    """Reject ambiguous source metadata joins rather than silently overwrite."""
    source = tmp_path / "source.json"
    source.write_text(json.dumps({
        "records": [{"record_id": "duplicate"}, {"record_id": "duplicate"}]
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate record_id"):
        load_source_metadata(source)

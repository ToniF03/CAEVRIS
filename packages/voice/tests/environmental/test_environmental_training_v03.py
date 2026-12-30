"""Tests for the V0.3 environmental classifier and training metrics."""
from __future__ import annotations

import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from caevris_voice.environmental.model_v03 import EnvironmentalCNN
from caevris_voice.environmental.train_v03 import (
    LogMelDataset,
    calculate_metrics,
    calculate_class_weights,
)


def test_model_returns_eight_logits():
    """Verify the CNN accepts one 198x64 feature map and returns eight logits."""
    model = EnvironmentalCNN(num_classes=8)
    output = model(torch.zeros(2, 1, 198, 64))
    assert output.shape == (2, 8)


def test_model_rejects_wrong_input_shape():
    """Reject feature tensors that do not match the frozen feature contract."""
    model = EnvironmentalCNN(num_classes=8)
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.zeros(2, 1, 200, 64))


def test_metrics_calculate_macro_f1_and_confusion_matrix():
    """Check a small known confusion matrix and its class metrics."""
    targets = np.asarray([0, 0, 1, 1], dtype=np.int64)
    predictions = np.asarray([0, 1, 1, 1], dtype=np.int64)
    metrics = calculate_metrics(targets, predictions, 2)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]


def test_dataset_resolves_relative_feature_paths(tmp_path):
    """Resolve feature paths relative to the feature manifest directory."""
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    np.save(feature_dir / "sample.npy", np.zeros((198, 64), dtype=np.float32))
    manifest = tmp_path / "feature_manifest.json"
    manifest.write_text(json.dumps({
        "records": [{
            "record_id": "sample",
            "feature_path": "features/sample.npy",
            "label": "animal_sound",
            "split": "train",
        }]
    }), encoding="utf-8")
    dataset = LogMelDataset(manifest, "train", ["animal_sound", "music_sound"])
    tensor, label = dataset[0]
    assert tuple(tensor.shape) == (1, 198, 64)
    assert label == 0


def test_class_weights_are_finite_and_positive(tmp_path):
    """Build bounded, finite class weights from training samples only."""
    manifest = tmp_path / "feature_manifest.json"
    records = [
        {"record_id": f"a-{index}", "feature_path": "unused.npy",
         "label": "animal_sound", "split": "train"}
        for index in range(8)
    ] + [
        {"record_id": "music-0", "feature_path": "unused.npy",
         "label": "music_sound", "split": "train"}
    ]
    manifest.write_text(json.dumps({"records": records}), encoding="utf-8")
    dataset = LogMelDataset(manifest, "train", ["animal_sound", "music_sound"])
    weights = calculate_class_weights(dataset, 2)
    assert torch.isfinite(weights).all()
    assert torch.all(weights > 0)
    assert weights[1] > weights[0]

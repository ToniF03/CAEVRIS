"""Tests for the six-class environmental CNN and training safeguards."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from caevris_voice.environmental.model import CNNConfig, LABELS, build_cnn
from caevris_voice.environmental.training import (
    _classification_metrics,
    validate_training_splits,
    run_model_smoke_test,
)


def test_cnn_forward_shape():
    """The CNN maps log-Mel features to six class logits."""
    model = build_cnn()
    output = model(torch.zeros(3, 1, 198, 64))
    assert tuple(output.shape) == (3, 6)
    assert len(LABELS) == 6


def test_cnn_rejects_wrong_mel_dimension():
    """The CNN rejects feature tensors with the wrong Mel dimension."""
    model = build_cnn()
    with pytest.raises(ValueError):
        model(torch.zeros(2, 1, 198, 40))


def test_training_guard_rejects_unassigned_pilot():
    """A single-session pilot cannot be used as train/test evaluation data."""
    records = [{"split": "unassigned", "split_group": "terra", "label": "background_noise"}]
    with pytest.raises(ValueError, match="train/validation/test"):
        validate_training_splits(records)


def test_training_guard_rejects_group_leakage():
    """A recording group must never occur in more than one partition."""
    records = [
        {"split": "train", "split_group": "session-a", "label": LABELS[0]},
        {"split": "train", "split_group": "session-b", "label": LABELS[1]},
        {"split": "validation", "split_group": "session-a", "label": LABELS[0]},
        {"split": "test", "split_group": "session-c", "label": LABELS[1]},
    ]
    with pytest.raises(ValueError, match="leakage"):
        validate_training_splits(records)


def test_training_guard_requires_all_six_classes_in_each_split():
    """Reject partitions that cannot support six-class evaluation."""
    records = []
    for split in ("train", "validation", "test"):
        for index, label in enumerate(LABELS[:-1]):
            records.append(
                {"split": split, "split_group": f"{split}-{index}", "label": label}
            )
    with pytest.raises(ValueError, match="music_sound"):
        validate_training_splits(records)


def test_macro_metrics_expose_weak_minority_class():
    """Macro-F1 and balanced accuracy give each class equal importance."""
    targets = np.asarray([0] * 8 + [1] * 2, dtype=np.int64)
    predictions = np.asarray([0] * 10, dtype=np.int64)
    metrics = _classification_metrics(targets, predictions)
    assert metrics["accuracy"] == 0.8
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] < metrics["accuracy"]
    assert metrics["per_class"][LABELS[1]]["recall"] == 0.0


def test_smoke_test_runs_forward_and_backward():
    """A synthetic batch completes a gradient pass without real audio."""
    result = run_model_smoke_test(device="cpu")
    assert result["status"] == "ok"
    assert result["output_shape"] == [4, 6]
    assert result["parameters"] > 0


def test_manifest_loader_accepts_only_configured_labels(tmp_path):
    """Reject labels that are not part of the six-class model."""
    from caevris_voice.environmental.training import load_feature_records

    manifest = tmp_path / "feature_manifest.json"
    manifest.write_text(
        json.dumps({"records": [{"label": "human_speech", "feature_path": "x.npy"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported classifier label"):
        load_feature_records(manifest)

"""Tests for the environmental CNN and leakage-safe training guards."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from caevris_voice.environmental.model import CNNConfig, LABELS, build_cnn
from caevris_voice.environmental.training import validate_training_splits, run_model_smoke_test


def test_cnn_forward_shape():
    """The CNN should map a batch of log-Mel features to eight logits."""
    model = build_cnn()
    output = model(torch.zeros(3, 1, 198, 64))
    assert tuple(output.shape) == (3, len(LABELS))


def test_cnn_rejects_wrong_mel_dimension():
    """The model should reject feature tensors with the wrong Mel dimension."""
    model = build_cnn()
    with pytest.raises(ValueError):
        model(torch.zeros(2, 1, 198, 40))


def test_training_guard_rejects_unassigned_pilot():
    """The one-session Terra pilot must not be used as a train/test split."""
    records = [{"split": "unassigned", "split_group": "terra", "label": "background_noise"}]
    with pytest.raises(ValueError, match="unassigned"):
        validate_training_splits(records)


def test_training_guard_rejects_group_leakage():
    """A recording group must never appear in more than one partition."""
    records = [
        {"split": "train", "split_group": "session-a", "label": "human_speech"},
        {"split": "train", "split_group": "session-b", "label": "background_noise"},
        {"split": "validation", "split_group": "session-a", "label": "human_speech"},
        {"split": "test", "split_group": "session-c", "label": "background_noise"},
    ]
    with pytest.raises(ValueError, match="leakage"):
        validate_training_splits(records)


def test_smoke_test_runs_forward_and_backward():
    """A synthetic batch should complete a full gradient pass without real audio."""
    result = run_model_smoke_test(device="cpu")
    assert result["status"] == "ok"
    assert result["output_shape"] == [4, 8]
    assert result["parameters"] > 0

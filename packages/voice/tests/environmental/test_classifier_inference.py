"""Tests for environmental classifier inference helpers."""

import numpy as np
import pytest

from caevris_voice.environmental.inference import (
    EnvironmentalSoundClassifier,
    WindowPrediction,
    summarize_predictions,
)


def test_summary_averages_window_probabilities():
    """The overall ranking should be based on mean window probabilities."""
    first = WindowPrediction(
        0.0, 2.0, "animal_sound", 0.7,
        {"animal_sound": 0.7, "music_sound": 0.3},
    )
    second = WindowPrediction(
        1.0, 3.0, "music_sound", 0.8,
        {"animal_sound": 0.2, "music_sound": 0.8},
    )
    result = summarize_predictions([first, second], top_k=2)
    assert result["window_count"] == 2
    assert result["top_predictions"][0]["label"] == "music_sound"
    assert result["top_predictions"][0]["probability"] == pytest.approx(0.55)


def test_summary_rejects_empty_predictions():
    """An empty inference result cannot be summarized."""
    with pytest.raises(ValueError, match="At least one"):
        summarize_predictions([])


def test_predict_audio_rejects_invalid_hop_without_loading_model(tmp_path):
    """Invalid window hops are rejected before feature inference begins."""
    classifier = object.__new__(EnvironmentalSoundClassifier)
    classifier.feature_config = type(
        "FeatureConfigStub", (), {"sample_rate": 16000, "clip_seconds": 2.0}
    )()
    with pytest.raises(ValueError, match="hop_seconds"):
        classifier.predict_audio(np.zeros(32000, dtype=np.float32), 16000, hop_seconds=3.0)

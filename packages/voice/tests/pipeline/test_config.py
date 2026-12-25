"""Tests for pipeline configuration and event payloads."""
import pytest
from caevris_voice.pipeline.config import PipelineConfig
from caevris_voice.pipeline.events import SpeechSegment
import numpy as np

def test_pipeline_config_defaults_are_valid():
    """Accept the default first-version timing configuration."""
    PipelineConfig().validate()

def test_pipeline_config_rejects_invalid_timing():
    """Reject invalid or contradictory timing settings."""
    with pytest.raises(ValueError):
        PipelineConfig(calibration_seconds=0).validate()

def test_speech_segment_duration():
    """Calculate speech segment duration from sample count."""
    segment = SpeechSegment(np.zeros(16000, dtype=np.float32), 16000, 0, 16000)
    assert segment.duration_seconds == 1.0

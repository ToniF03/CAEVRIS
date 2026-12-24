
"""Tests for temporal voice activity detection."""

import pytest

from caevris_voice.audio.activity import (
    ActivityState,
    AudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMetrics


def create_metrics(dbfs: float, sample_count: int = 1600) -> AudioMetrics:
    """Create test metrics representing an audio block at a given level."""
    return AudioMetrics(
        rms=0.1,
        peak=0.1,
        dbfs=dbfs,
        clipping_samples=0,
        clipping_ratio=0.0,
        is_silent=False,
        sample_count=sample_count,
    )


def test_initial_state():
    """Verify that the detector starts in the idle state."""
    detector = AudioActivityDetector()

    assert detector.state == ActivityState.IDLE


def test_speech_start_requires_minimum_duration():
    """Verify that speech is confirmed only after the minimum duration."""
    detector = AudioActivityDetector()

    first = detector.process(create_metrics(-35.0))
    second = detector.process(create_metrics(-35.0))

    assert first.state == ActivityState.STARTING
    assert first.speech_started is False

    assert second.state == ActivityState.ACTIVE
    assert second.speech_started is True
    assert second.is_speech is True


def test_short_noise_does_not_trigger_speech():
    """Verify that a short loud sound does not trigger speech detection."""
    detector = AudioActivityDetector()

    result = detector.process(create_metrics(-30.0))

    assert result.state == ActivityState.STARTING

    result = detector.process(create_metrics(-60.0))

    assert result.state == ActivityState.IDLE
    assert result.speech_started is False
    assert result.is_speech is False



def test_speech_end_requires_minimum_silence():
    """Verify that speech remains active until 500 ms of silence have elapsed."""
    detector = AudioActivityDetector()

    detector.process(create_metrics(-30.0))
    detector.process(create_metrics(-30.0))

    silence_results = [
        detector.process(create_metrics(-60.0))
        for _ in range(5)
    ]

    assert silence_results[0].state == ActivityState.STOPPING
    assert silence_results[0].is_speech is True

    assert silence_results[1].state == ActivityState.STOPPING
    assert silence_results[1].speech_ended is False

    assert silence_results[2].state == ActivityState.STOPPING
    assert silence_results[2].speech_ended is False

    assert silence_results[3].state == ActivityState.STOPPING
    assert silence_results[3].speech_ended is False

    assert silence_results[4].state == ActivityState.IDLE
    assert silence_results[4].speech_ended is True
    assert silence_results[4].is_speech is False


def test_speech_resumes_during_hangover():
    """Verify that speech resumes without a new start event during hangover."""
    detector = AudioActivityDetector()

    detector.process(create_metrics(-30.0))
    detector.process(create_metrics(-30.0))
    detector.process(create_metrics(-60.0))

    result = detector.process(create_metrics(-30.0))

    assert result.state == ActivityState.ACTIVE
    assert result.is_speech is True
    assert result.speech_started is False


def test_reset():
    """Verify that reset returns the detector to its initial state."""
    detector = AudioActivityDetector()

    detector.process(create_metrics(-30.0))
    detector.reset()

    assert detector.state == ActivityState.IDLE


def test_invalid_threshold_order():
    """Verify that the stop threshold must be lower than the start threshold."""
    with pytest.raises(ValueError):
        AudioActivityDetector(
            start_threshold_dbfs=-50.0,
            stop_threshold_dbfs=-40.0,
        )


def test_invalid_sample_rate():
    """Verify that zero or negative sample rates are rejected."""
    with pytest.raises(ValueError):
        AudioActivityDetector(sample_rate=0)


"""Tests for audio signal monitoring."""

import numpy as np
import pytest

from caevris_voice.audio.monitor import AudioMonitor


def test_silence_detection():
    """Verify that a zero-valued signal is classified as silent."""
    monitor = AudioMonitor()

    audio = np.zeros(16000, dtype=np.float32)
    metrics = monitor.analyze(audio)

    assert metrics.rms == 0.0
    assert metrics.peak == 0.0
    assert metrics.dbfs == float("-inf")
    assert metrics.is_silent is True
    assert metrics.sample_count == 16000


def test_rms_and_peak_calculation():
    """Verify RMS and peak calculations for a known signal."""
    monitor = AudioMonitor()

    audio = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32)
    metrics = monitor.analyze(audio)

    assert metrics.rms == pytest.approx(0.5)
    assert metrics.peak == pytest.approx(0.5)
    assert metrics.dbfs == pytest.approx(
        20.0 * np.log10(0.5)
    )


def test_clipping_detection():
    """Verify that samples exceeding the clipping threshold are counted."""
    monitor = AudioMonitor(clipping_threshold=0.999)

    audio = np.array([0.2, 0.999, -1.0, 0.5], dtype=np.float32)
    metrics = monitor.analyze(audio)

    assert metrics.clipping_samples == 2
    assert metrics.clipping_ratio == pytest.approx(0.5)


def test_silence_threshold():
    """Verify that signals below the configured RMS threshold are silent."""
    monitor = AudioMonitor(silence_threshold_dbfs=-40.0)

    audio = np.full(1000, 0.001, dtype=np.float32)
    metrics = monitor.analyze(audio)

    assert metrics.dbfs == pytest.approx(-60.0)
    assert metrics.is_silent is True


def test_multichannel_audio():
    """Verify that measurements include all channels."""
    monitor = AudioMonitor()

    audio = np.array(
        [
            [0.5, 0.0],
            [0.5, 0.0],
        ],
        dtype=np.float32,
    )

    metrics = monitor.analyze(audio)

    assert metrics.sample_count == 4
    assert metrics.rms == pytest.approx(
        np.sqrt(0.125)
    )
    assert metrics.peak == pytest.approx(0.5)


def test_empty_audio_raises_error():
    """Verify that empty audio blocks are rejected."""
    monitor = AudioMonitor()

    with pytest.raises(ValueError):
        monitor.analyze(np.array([], dtype=np.float32))


def test_non_finite_audio_raises_error():
    """Verify that NaN and infinite samples are rejected."""
    monitor = AudioMonitor()

    audio = np.array([0.1, np.nan, 0.2], dtype=np.float32)

    with pytest.raises(ValueError):
        monitor.analyze(audio)


def test_invalid_clipping_threshold():
    """Verify that invalid clipping thresholds are rejected."""
    with pytest.raises(ValueError):
        AudioMonitor(clipping_threshold=0.0)


def test_invalid_silence_threshold():
    """Verify that positive silence thresholds are rejected."""
    with pytest.raises(ValueError):
        AudioMonitor(silence_threshold_dbfs=1.0)

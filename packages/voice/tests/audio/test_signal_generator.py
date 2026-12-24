
"""Tests for synthetic audio signal generation."""

import numpy as np
import pytest

from caevris_voice.audio.monitor import AudioMonitor

from caevris_voice.audio.signal_generator import (
    generate_silence,
    generate_speech_like_signal,
    generate_tone,
    generate_white_noise,
    split_into_blocks,
)


def test_generate_silence():
    """Verify that generated silence contains only zero samples."""
    signal = generate_silence(1.0)

    assert signal.dtype == np.float32
    assert signal.size == 16000
    assert np.all(signal == 0.0)


def test_generate_white_noise():
    """Verify that generated noise reaches its requested RMS level."""
    signal = generate_white_noise(1.0, -40.0)

    metrics = AudioMonitor().analyze(signal)

    assert metrics.dbfs == pytest.approx(-40.0, abs=0.01)


def test_white_noise_is_reproducible():
    """Verify that equal seeds produce identical noise signals."""
    first = generate_white_noise(1.0, -40.0, seed=123)
    second = generate_white_noise(1.0, -40.0, seed=123)

    assert np.array_equal(first, second)


def test_generate_tone():
    """Verify that generated sine waves have the requested RMS level."""
    signal = generate_tone(1.0, -20.0, frequency=440.0)

    metrics = AudioMonitor().analyze(signal)

    assert metrics.dbfs == pytest.approx(-20.0, abs=0.01)


def test_generate_speech_like_signal():
    """Verify that the artificial harmonic signal has the expected level."""
    signal = generate_speech_like_signal(1.0, -30.0)

    metrics = AudioMonitor().analyze(signal)

    assert metrics.dbfs == pytest.approx(-30.0, abs=0.01)


def test_split_into_blocks():
    """Verify that signals are split without losing samples."""
    signal = generate_silence(1.0)

    blocks = split_into_blocks(signal, 320)

    assert len(blocks) == 50
    assert sum(block.size for block in blocks) == signal.size


def test_split_preserves_remaining_samples():
    """Verify that the final block retains its remaining samples."""
    signal = np.arange(1000, dtype=np.float32)

    blocks = split_into_blocks(signal, 320)

    assert [block.size for block in blocks] == [320, 320, 320, 40]


def test_invalid_duration():
    """Verify that non-positive durations are rejected."""
    with pytest.raises(ValueError):
        generate_silence(0.0)


def test_invalid_frequency():
    """Verify that frequencies outside the valid range are rejected."""
    with pytest.raises(ValueError):
        generate_tone(1.0, -20.0, frequency=8000.0)


def test_invalid_block_size():
    """Verify that non-positive block sizes are rejected."""
    signal = generate_silence(1.0)

    with pytest.raises(ValueError):
        split_into_blocks(signal, 0)

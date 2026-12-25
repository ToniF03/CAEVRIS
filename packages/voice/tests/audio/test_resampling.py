"""Tests for the windowed-sinc audio resampler."""

import numpy as np
import pytest

from caevris_voice.audio.resampling import resample_audio


def _tone(frequency: float, sample_rate: int, duration: float) -> np.ndarray:
    """Create a deterministic sine wave for resampler tests."""
    time = np.arange(round(sample_rate * duration), dtype=np.float64) / sample_rate
    return np.sin(2.0 * np.pi * frequency * time).astype(np.float32)


def test_resample_22050_to_16000_preserves_duration() -> None:
    """Convert the Piper sample rate while keeping duration nearly constant."""
    audio = _tone(440.0, 22050, 1.0)

    result = resample_audio(audio, 22050, 16000)

    assert result.dtype == np.float32
    assert result.ndim == 1
    assert len(result) == 16000
    assert abs(len(result) / 16000 - len(audio) / 22050) <= 0.5 / 16000


def test_resample_preserves_passband_tone_amplitude() -> None:
    """Keep a tone well below the new Nyquist frequency."""
    audio = _tone(1000.0, 22050, 1.0)

    result = resample_audio(audio, 22050, 16000)

    measured_rms = float(np.sqrt(np.mean(result[100:-100] ** 2)))
    expected_rms = 1.0 / np.sqrt(2.0)
    assert measured_rms == pytest.approx(expected_rms, rel=0.02)


def test_downsampling_attenuates_frequencies_above_target_nyquist() -> None:
    """Suppress a 9 kHz tone that cannot be represented at 16 kHz."""
    audio = _tone(9000.0, 22050, 1.0)

    result = resample_audio(audio, 22050, 16000)

    measured_rms = float(np.sqrt(np.mean(result[100:-100] ** 2)))
    assert measured_rms < 0.02


def test_same_sample_rate_returns_independent_copy() -> None:
    """Avoid unnecessary filtering while returning independent storage."""
    audio = _tone(440.0, 16000, 0.1)

    result = resample_audio(audio, 16000, 16000)

    np.testing.assert_array_equal(result, audio)
    assert result.dtype == np.float32
    assert not np.shares_memory(result, audio)


def test_upsampling_changes_sample_count_and_keeps_signal_finite() -> None:
    """Upsample audio without introducing non-finite output values."""
    audio = _tone(440.0, 16000, 0.25)

    result = resample_audio(audio, 16000, 22050)

    expected_length = int(np.floor(len(audio) * 22050 / 16000 + 0.5))
    assert len(result) == expected_length
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    ("audio", "original_rate", "target_rate", "exception"),
    [
        (np.array([], dtype=np.float32), 16000, 22050, ValueError),
        (np.zeros((10, 2), dtype=np.float32), 16000, 22050, ValueError),
        (np.zeros(10, dtype=np.int16), 16000, 22050, TypeError),
        (np.array([0.0, np.nan], dtype=np.float32), 16000, 22050, ValueError),
        (np.zeros(10, dtype=np.float32), 0, 22050, ValueError),
        (np.zeros(10, dtype=np.float32), 16000, -1, ValueError),
        (np.zeros(10, dtype=np.float32), True, 22050, TypeError),
    ],
)
def test_invalid_inputs_are_rejected(
    audio: np.ndarray,
    original_rate: int,
    target_rate: int,
    exception: type[Exception],
) -> None:
    """Reject malformed signals and invalid sample-rate arguments."""
    with pytest.raises(exception):
        resample_audio(audio, original_rate, target_rate)


def test_invalid_filter_parameters_are_rejected() -> None:
    """Validate filter length, Kaiser beta, and chunk size."""
    audio = _tone(440.0, 22050, 0.1)

    with pytest.raises(ValueError):
        resample_audio(audio, 22050, 16000, filter_half_length=0)
    with pytest.raises(ValueError):
        resample_audio(audio, 22050, 16000, beta=-1.0)
    with pytest.raises(ValueError):
        resample_audio(audio, 22050, 16000, chunk_size=0)

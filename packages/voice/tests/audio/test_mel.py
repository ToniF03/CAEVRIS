
"""Tests for Mel-scale conversion and filterbank operations."""

import numpy as np
import pytest

from caevris_voice.audio.features.mel import (
    apply_mel_filterbank,
    create_mel_filterbank,
    hz_to_mel,
    mel_to_hz,
)


def test_hz_mel_roundtrip():
    """Verify that Hertz-to-Mel conversion is reversible."""
    frequencies = np.array([0.0, 100.0, 440.0, 1000.0, 8000.0])

    result = mel_to_hz(hz_to_mel(frequencies))

    np.testing.assert_allclose(result, frequencies, atol=1e-9)


def test_mel_filterbank_shape():
    """Verify the expected filterbank dimensions."""
    filterbank = create_mel_filterbank(
        sample_rate=16000,
        fft_length=400,
        n_mels=40,
    )

    assert filterbank.filters.shape == (40, 201)
    assert filterbank.center_frequencies.shape == (40,)
    assert filterbank.frequency_bins.shape == (201,)


def test_filterbank_non_negative():
    """Ensure that all filter weights are non-negative."""
    filterbank = create_mel_filterbank(16000, 400)

    assert np.all(filterbank.filters >= 0)


def test_filterbank_has_positive_weights():
    """Ensure that every filter contains positive weights."""
    filterbank = create_mel_filterbank(16000, 400)

    assert np.all(np.sum(filterbank.filters, axis=1) > 0)


def test_filterbank_centers_are_increasing():
    """Verify that Mel filter center frequencies are increasing."""
    filterbank = create_mel_filterbank(16000, 400)

    assert np.all(np.diff(filterbank.center_frequencies) > 0)


def test_filterbank_respects_frequency_range():
    """Verify that filter centers remain within the configured range."""
    filterbank = create_mel_filterbank(
        sample_rate=16000,
        fft_length=400,
        n_mels=40,
        f_min=100.0,
        f_max=7000.0,
    )

    assert filterbank.center_frequencies[0] > 100.0
    assert filterbank.center_frequencies[-1] < 7000.0


def test_apply_filterbank_single_spectrum():
    """Verify Mel projection for a single power spectrum."""
    filterbank = create_mel_filterbank(16000, 400)

    power = np.ones(201, dtype=np.float64)

    result = apply_mel_filterbank(power, filterbank)

    assert result.shape == (40,)
    assert np.all(result > 0)


def test_apply_filterbank_batch():
    """Verify Mel projection for multiple power spectra."""
    filterbank = create_mel_filterbank(16000, 400)

    power = np.ones((10, 201), dtype=np.float64)

    result = apply_mel_filterbank(power, filterbank)

    assert result.shape == (10, 40)


def test_filterbank_rejects_mismatched_spectrum():
    """Reject spectra with an incompatible frequency dimension."""
    filterbank = create_mel_filterbank(16000, 400)

    with pytest.raises(ValueError):
        apply_mel_filterbank(np.ones(100), filterbank)


def test_filterbank_rejects_negative_power():
    """Reject negative power values."""
    filterbank = create_mel_filterbank(16000, 400)

    power = np.ones(201)
    power[10] = -1.0

    with pytest.raises(ValueError):
        apply_mel_filterbank(power, filterbank)


@pytest.mark.parametrize(
    "arguments",
    [
        {"sample_rate": 0, "fft_length": 400},
        {"sample_rate": 16000, "fft_length": 0},
        {"sample_rate": 16000, "fft_length": 400, "n_mels": 0},
        {"sample_rate": 16000, "fft_length": 400, "f_min": 8000, "f_max": 100},
        {"sample_rate": 16000, "fft_length": 400, "f_max": 9000},
    ],
)
def test_invalid_filterbank_arguments(arguments):
    """Reject invalid Mel filterbank configurations."""
    with pytest.raises(ValueError):
        create_mel_filterbank(**arguments)


def test_too_many_filters_for_fft_resolution():
    """Reject filterbanks whose filters cannot be represented by FFT bins."""
    with pytest.raises(ValueError):
        create_mel_filterbank(
            sample_rate=16000,
            fft_length=400,
            n_mels=300,
        )


@pytest.mark.parametrize("frequency", [-1.0, np.nan, np.inf])
def test_hz_to_mel_rejects_invalid_values(frequency):
    """Reject invalid Hertz values."""
    with pytest.raises(ValueError):
        hz_to_mel(frequency)


@pytest.mark.parametrize("mel", [-1.0, np.nan, np.inf])
def test_mel_to_hz_rejects_invalid_values(mel):
    """Reject invalid Mel values."""
    with pytest.raises(ValueError):
        mel_to_hz(mel)


def test_filterbank_metadata():
    """Verify that filterbank metadata matches its configuration."""
    filterbank = create_mel_filterbank(
        sample_rate=16000,
        fft_length=400,
        n_mels=40,
    )

    assert filterbank.sample_rate == 16000
    assert filterbank.fft_length == 400
    assert filterbank.f_min == 0.0
    assert filterbank.f_max == 8000.0

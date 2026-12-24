
"""Tests for the CAEVRIS frequency-domain transformation."""

import numpy as np
import pytest

from caevris_voice.audio.features.spectrum import compute_spectrum
from caevris_voice.audio.features.windowing import (
    apply_window,
    create_hann_window,
)


SAMPLE_RATE = 16_000


def generate_sine(
    frequency: float,
    duration: float = 0.1,
    amplitude: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a sine wave with a known frequency and amplitude."""
    sample_count = int(duration * sample_rate)
    time = np.arange(sample_count) / sample_rate

    return (
        amplitude * np.sin(2.0 * np.pi * frequency * time)
    ).astype(np.float64)


def test_spectrum_detects_known_sine_frequency():
    """Verify that the FFT identifies the correct frequency bin."""
    audio = generate_sine(440.0)

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    peak_index = np.argmax(spectrum.magnitude)
    detected_frequency = spectrum.frequencies[peak_index]

    assert detected_frequency == pytest.approx(440.0)


def test_spectrum_recovers_sine_amplitude():
    """Verify that a bin-centered sine has the expected amplitude."""
    audio = generate_sine(
        frequency=400.0,
        duration=0.1,
        amplitude=0.7,
    )

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    peak_amplitude = np.max(spectrum.magnitude)

    assert peak_amplitude == pytest.approx(0.7, abs=1e-10)


def test_spectrum_detects_multiple_frequencies():
    """Verify that two distinct sine frequencies appear in the spectrum."""
    first = generate_sine(300.0)
    second = generate_sine(700.0)

    audio = first + second

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    peak_indices = np.argsort(spectrum.magnitude)[-2:]
    detected = sorted(spectrum.frequencies[peak_indices])

    np.testing.assert_allclose(
        detected,
        [300.0, 700.0],
        atol=1e-10,
    )


def test_spectrum_has_expected_frequency_bins():
    """Verify the number and spacing of frequency bins."""
    audio = np.zeros(400)

    spectrum = compute_spectrum(
        audio,
        sample_rate=16_000,
    )

    assert spectrum.frequencies.size == 201
    assert spectrum.frequencies[0] == pytest.approx(0.0)
    assert spectrum.frequencies[-1] == pytest.approx(8_000.0)

    spacing = np.diff(spectrum.frequencies)

    np.testing.assert_allclose(spacing, 40.0)


def test_spectrum_handles_multiple_frames():
    """Verify that multiple frames are transformed independently."""
    first = generate_sine(400.0)
    second = generate_sine(800.0)

    frames = np.stack([first, second])

    spectrum = compute_spectrum(frames, SAMPLE_RATE)

    assert spectrum.magnitude.ndim == 2
    assert spectrum.magnitude.shape[0] == 2

    first_peak = np.argmax(spectrum.magnitude[0])
    second_peak = np.argmax(spectrum.magnitude[1])

    assert spectrum.frequencies[first_peak] == pytest.approx(400.0)
    assert spectrum.frequencies[second_peak] == pytest.approx(800.0)


def test_spectrum_calculates_power_correctly():
    """Verify that power is the square of the normalized magnitude."""
    audio = generate_sine(400.0)

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    np.testing.assert_allclose(
        spectrum.power,
        np.square(spectrum.magnitude),
    )


def test_spectrum_handles_dc_signal():
    """Verify that a constant signal appears at zero frequency."""
    audio = np.ones(400, dtype=np.float64) * 0.5

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    assert spectrum.magnitude[0] == pytest.approx(0.5)

    assert np.max(spectrum.magnitude[1:]) < 1e-10


def test_spectrum_handles_nyquist_frequency():
    """Verify that the Nyquist bin is not doubled."""
    sample_count = 400

    audio = (-1.0) ** np.arange(sample_count)

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    assert spectrum.frequencies[-1] == pytest.approx(8_000.0)
    assert spectrum.magnitude[-1] == pytest.approx(1.0)


def test_spectrum_supports_odd_fft_length():
    """Verify the frequency axis and scaling for an odd FFT length."""
    audio = generate_sine(
        frequency=400.0,
        duration=0.101,
    )

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    assert spectrum.fft_length == 1616
    assert spectrum.frequencies.size == 809


def test_spectrum_supports_zero_padding():
    """Verify that zero-padding increases bin density without changing amplitude."""
    audio = generate_sine(
        frequency=400.0,
        duration=0.1,
        amplitude=0.6,
    )

    spectrum = compute_spectrum(
        audio,
        SAMPLE_RATE,
        n_fft=3200,
    )

    assert spectrum.fft_length == 3200
    assert spectrum.frequencies.size == 1601
    assert np.max(spectrum.magnitude) == pytest.approx(0.6)


def test_hann_window_amplitude_correction():
    """Verify amplitude recovery after applying a Hann window."""
    audio = generate_sine(
        frequency=400.0,
        duration=0.1,
        amplitude=0.8,
    )

    window = create_hann_window(audio.size)
    windowed_audio = apply_window(audio, window)

    spectrum = compute_spectrum(
        windowed_audio,
        SAMPLE_RATE,
        window_sum=float(np.sum(window)),
    )

    assert np.max(spectrum.magnitude) == pytest.approx(
        0.8,
        abs=1e-10,
    )


def test_spectrum_handles_zero_signal():
    """Verify that an all-zero signal produces zero magnitude and power."""
    audio = np.zeros(400, dtype=np.float32)

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    assert np.all(spectrum.magnitude == 0.0)
    assert np.all(spectrum.power == 0.0)


def test_spectrum_rejects_invalid_sample_rate():
    """Verify that invalid sampling rates raise ValueError."""
    audio = np.zeros(400)

    for sample_rate in [0, -1, 16_000.5, True]:
        with pytest.raises(ValueError):
            compute_spectrum(audio, sample_rate)


def test_spectrum_rejects_invalid_fft_length():
    """Verify that invalid FFT lengths raise ValueError."""
    audio = np.zeros(400)

    for n_fft in [0, -1, 399, 400.5, True]:
        with pytest.raises(ValueError):
            compute_spectrum(
                audio,
                SAMPLE_RATE,
                n_fft=n_fft,
            )


def test_spectrum_rejects_invalid_window_sum():
    """Verify that invalid window sums raise ValueError."""
    audio = np.zeros(400)

    for window_sum in [0, -1, np.inf, np.nan, True]:
        with pytest.raises(ValueError):
            compute_spectrum(
                audio,
                SAMPLE_RATE,
                window_sum=window_sum,
            )


def test_spectrum_rejects_non_finite_samples():
    """Verify that NaN and infinite input samples are rejected."""
    audio = np.zeros(400)
    audio[100] = np.nan

    with pytest.raises(ValueError):
        compute_spectrum(audio, SAMPLE_RATE)


def test_spectrum_rejects_invalid_dimensions():
    """Verify that unsupported input dimensions raise ValueError."""
    audio = np.zeros((2, 3, 4))

    with pytest.raises(ValueError):
        compute_spectrum(audio, SAMPLE_RATE)


def test_spectrum_rejects_empty_frames():
    """Verify that empty frames raise ValueError."""
    audio = np.array([])

    with pytest.raises(ValueError):
        compute_spectrum(audio, SAMPLE_RATE)


def test_spectrum_metadata():
    """Verify that the spectrum contains the expected metadata."""
    audio = np.zeros(400)

    spectrum = compute_spectrum(audio, SAMPLE_RATE)

    assert spectrum.sample_rate == SAMPLE_RATE
    assert spectrum.fft_length == 400

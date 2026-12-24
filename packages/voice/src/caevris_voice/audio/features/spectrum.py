
"""Frequency-domain transformations for the CAEVRIS audio pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Spectrum:
    """Container for a one-sided audio frequency spectrum.

    Attributes:
        frequencies: Frequency values in Hz.
        magnitude: One-sided amplitude spectrum.
        power: Squared magnitude spectrum.
        sample_rate: Sampling rate of the original audio in Hz.
        fft_length: Number of points used by the FFT.
    """

    frequencies: np.ndarray
    magnitude: np.ndarray
    power: np.ndarray
    sample_rate: int
    fft_length: int


def compute_spectrum(
    frames: np.ndarray,
    sample_rate: int,
    window_sum: float | None = None,
    n_fft: int | None = None,
) -> Spectrum:
    """Calculate the one-sided amplitude and power spectrum of audio frames.

    The input may contain one frame or multiple frames. The last axis
    represents the samples within each frame.

    The magnitude is normalized by the sum of the applied window
    coefficients. If window_sum is omitted, the frame length is used,
    which corresponds to an unwindowed signal.

    Interior positive-frequency bins are doubled to account for the
    omitted negative-frequency components. The DC bin and, for even
    FFT lengths, the Nyquist bin are not doubled.

    Zero-padding is supported through n_fft. It increases frequency-bin
    density but does not increase the actual spectral resolution.

    Args:
        frames: One-dimensional frame or two-dimensional frame matrix.
        sample_rate: Sampling rate in samples per second.
        window_sum: Sum of the window coefficients used before the FFT.
            Omit this for unwindowed frames.
        n_fft: FFT length. Must be at least as large as the frame length.
            Defaults to the frame length.

    Returns:
        A Spectrum containing frequencies, one-sided magnitude,
        squared magnitude, sample rate, and FFT length.

    Raises:
        TypeError: If frames contain non-numeric data.
        ValueError: If the input dimensions, values, or parameters
            are invalid.
    """
    audio = np.asarray(frames)

    if not np.issubdtype(audio.dtype, np.number):
        raise TypeError("Frames must contain numeric values.")

    if audio.ndim not in (1, 2):
        raise ValueError("Frames must be one- or two-dimensional.")

    if audio.shape[-1] == 0:
        raise ValueError("Frames must not be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Frames must contain only finite values.")

    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, (int, np.integer))
        or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be a positive integer.")

    frame_length = audio.shape[-1]

    if n_fft is None:
        fft_length = frame_length
    else:
        if (
            isinstance(n_fft, bool)
            or not isinstance(n_fft, (int, np.integer))
            or n_fft <= 0
        ):
            raise ValueError("n_fft must be a positive integer.")

        fft_length = int(n_fft)

    if fft_length < frame_length:
        raise ValueError("n_fft must not be shorter than the frame length.")

    if window_sum is None:
        normalization_factor = float(frame_length)
    else:
        if (
            isinstance(window_sum, bool)
            or not isinstance(window_sum, (int, float, np.integer, np.floating))
            or not np.isfinite(window_sum)
            or window_sum <= 0
        ):
            raise ValueError("window_sum must be a positive finite number.")

        normalization_factor = float(window_sum)

    # Convert to float64 to keep numerical behavior predictable.
    audio = audio.astype(np.float64, copy=False)

    # Calculate the one-sided complex frequency spectrum.
    complex_spectrum = np.fft.rfft(audio, n=fft_length, axis=-1)

    # Convert complex values into absolute magnitudes.
    magnitude = np.abs(complex_spectrum) / normalization_factor

    # Compensate for the omitted negative-frequency components.
    if fft_length % 2 == 0:
        magnitude[..., 1:-1] *= 2.0
    else:
        magnitude[..., 1:] *= 2.0

    # Power spectrum based on the normalized one-sided magnitude.
    power = np.square(magnitude)

    # Generate the corresponding frequency values.
    frequencies = np.fft.rfftfreq(
        fft_length,
        d=1.0 / float(sample_rate),
    )

    return Spectrum(
        frequencies=frequencies,
        magnitude=magnitude,
        power=power,
        sample_rate=int(sample_rate),
        fft_length=int(fft_length),
    )

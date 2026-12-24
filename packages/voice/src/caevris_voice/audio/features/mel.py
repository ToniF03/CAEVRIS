
"""Mel-scale filterbank generation and application."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MelFilterbank:
    """Store a Mel filterbank and its frequency metadata."""

    filters: NDArray[np.float64]
    center_frequencies: NDArray[np.float64]
    frequency_bins: NDArray[np.float64]
    sample_rate: int
    fft_length: int
    f_min: float
    f_max: float


def hz_to_mel(frequency: NDArray | float) -> NDArray[np.float64]:
    """Convert frequencies in Hertz to the HTK Mel scale."""
    frequency_array = np.asarray(frequency, dtype=np.float64)

    if not np.all(np.isfinite(frequency_array)):
        raise ValueError("Frequency values must be finite.")

    if np.any(frequency_array < 0):
        raise ValueError("Frequency values must not be negative.")

    return 2595.0 * np.log10(1.0 + frequency_array / 700.0)


def mel_to_hz(mel: NDArray | float) -> NDArray[np.float64]:
    """Convert HTK Mel values back to frequencies in Hertz."""
    mel_array = np.asarray(mel, dtype=np.float64)

    if not np.all(np.isfinite(mel_array)):
        raise ValueError("Mel values must be finite.")

    if np.any(mel_array < 0):
        raise ValueError("Mel values must not be negative.")

    return 700.0 * (10.0 ** (mel_array / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int,
    fft_length: int,
    n_mels: int = 40,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> MelFilterbank:
    """Create triangular filters distributed uniformly on the Mel scale."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError("Sample rate must be an integer.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if isinstance(fft_length, bool) or not isinstance(fft_length, int):
        raise ValueError("FFT length must be an integer.")

    if fft_length <= 0:
        raise ValueError("FFT length must be positive.")

    if isinstance(n_mels, bool) or not isinstance(n_mels, int):
        raise ValueError("Number of Mel filters must be an integer.")

    if n_mels <= 0:
        raise ValueError("Number of Mel filters must be positive.")

    if f_max is None:
        f_max = sample_rate / 2.0

    if not np.isfinite(f_min) or not np.isfinite(f_max):
        raise ValueError("Frequency limits must be finite.")

    if f_min < 0 or f_max <= f_min:
        raise ValueError("Invalid frequency range.")

    if f_max > sample_rate / 2.0:
        raise ValueError("Maximum frequency exceeds Nyquist frequency.")

    # Calculate equally spaced points on the Mel scale.
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)

    mel_points = np.linspace(
        mel_min,
        mel_max,
        n_mels + 2,
        dtype=np.float64,
    )

    hz_points = mel_to_hz(mel_points)

    # FFT frequency bins.
    frequency_bins = np.fft.rfftfreq(
        fft_length,
        d=1.0 / sample_rate,
    )

    filters = np.zeros(
        (n_mels, frequency_bins.size),
        dtype=np.float64,
    )

    # Construct triangular filters.
    for index in range(n_mels):
        left = hz_points[index]
        center = hz_points[index + 1]
        right = hz_points[index + 2]

        rising = (frequency_bins - left) / (center - left)
        falling = (right - frequency_bins) / (right - center)

        filters[index] = np.maximum(
            0.0,
            np.minimum(rising, falling),
        )

    # Normalize each filter to unit area.
    widths = np.diff(hz_points)

    for index in range(n_mels):
        area = np.sum(filters[index]) * (
            sample_rate / fft_length
        )

        if area <= 0:
            raise ValueError(
                f"Mel filter {index} contains no FFT bins. "
                "Reduce n_mels or increase fft_length."
            )

        filters[index] /= area

    return MelFilterbank(
        filters=filters,
        center_frequencies=hz_points[1:-1],
        frequency_bins=frequency_bins,
        sample_rate=sample_rate,
        fft_length=fft_length,
        f_min=float(f_min),
        f_max=float(f_max),
    )


def apply_mel_filterbank(
    power_spectrum: NDArray,
    filterbank: MelFilterbank,
) -> NDArray[np.float64]:
    """Project one or multiple power spectra onto Mel bands."""
    spectrum = np.asarray(power_spectrum)

    if spectrum.ndim not in (1, 2):
        raise ValueError("Power spectrum must be 1D or 2D.")

    if spectrum.shape[-1] != filterbank.filters.shape[-1]:
        raise ValueError(
            "Power spectrum frequency dimension does not match "
            "the Mel filterbank."
        )

    if not np.issubdtype(spectrum.dtype, np.number):
        raise ValueError("Power spectrum must be numeric.")

    spectrum = spectrum.astype(np.float64, copy=False)

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Power spectrum must contain finite values.")

    if np.any(spectrum < 0):
        raise ValueError("Power spectrum must not contain negative values.")

    return spectrum @ filterbank.filters.T

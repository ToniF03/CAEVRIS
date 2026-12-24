"""Frame-level acoustic features for CAEVRIS voice activity analysis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .extractor import FeatureResult


@dataclass(frozen=True, slots=True)
class AcousticFeatureResult:
    """Store acoustic features calculated for each audio frame.

    All fields contain one value per frame. Spectral centroid is measured in
    hertz; RMS is a linear amplitude value; the remaining features are
    dimensionless.
    """

    rms: NDArray[np.float64]
    zero_crossing_rate: NDArray[np.float64]
    spectral_centroid: NDArray[np.float64]
    spectral_flatness: NDArray[np.float64]
    spectral_flux: NDArray[np.float64]

    @property
    def feature_matrix(self) -> NDArray[np.float64]:
        """Return the features as an (frames, features) matrix.

        The column order is RMS, zero-crossing rate, spectral centroid,
        spectral flatness, and spectral flux.
        """
        return np.column_stack(
            (
                self.rms,
                self.zero_crossing_rate,
                self.spectral_centroid,
                self.spectral_flatness,
                self.spectral_flux,
            )
        )


def compute_acoustic_features(
    result: FeatureResult,
    *,
    amin: float = 1e-12,
) -> AcousticFeatureResult:
    """Calculate five frame-level acoustic features from extracted audio.

    RMS and zero-crossing rate are calculated from the unwindowed frames.
    Spectral features use the magnitude and power spectra already calculated
    by ``FeatureExtractor``. Spectral flux is the positive, L2 change between
    consecutive L1-normalized magnitude spectra; its first-frame value is 0.

    Args:
        result: Output returned by ``FeatureExtractor.extract``.
        amin: Positive floor used to stabilize spectral divisions and logs.

    Returns:
        One value per input frame for each acoustic feature.

    Raises:
        ValueError: If feature arrays have inconsistent shapes, contain
            non-finite values, or ``amin`` is not positive and finite.
    """
    if not np.isfinite(amin) or amin <= 0:
        raise ValueError("amin must be finite and positive.")

    frames = np.asarray(result.frames, dtype=np.float64)
    magnitude = np.asarray(result.spectrum.magnitude, dtype=np.float64)
    power = np.asarray(result.spectrum.power, dtype=np.float64)
    frequencies = np.asarray(result.spectrum.frequencies, dtype=np.float64)

    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] == 0:
        raise ValueError("Frames must be a non-empty two-dimensional array.")

    expected_shape = (frames.shape[0], frequencies.size)
    if magnitude.shape != expected_shape or power.shape != expected_shape:
        raise ValueError("Spectrum arrays do not match the frame and frequency dimensions.")

    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError("Frequencies must be a non-empty one-dimensional array.")

    for name, values in (
        ("frames", frames),
        ("magnitude", magnitude),
        ("power", power),
        ("frequencies", frequencies),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values.")

    if np.any(magnitude < 0) or np.any(power < 0) or np.any(frequencies < 0):
        raise ValueError("Magnitude, power, and frequencies must be non-negative.")

    rms = np.sqrt(np.mean(np.square(frames), axis=1))

    if frames.shape[1] < 2:
        zero_crossing_rate = np.zeros(frames.shape[0], dtype=np.float64)
    else:
        crossings = (frames[:, :-1] * frames[:, 1:]) < 0
        zero_crossing_rate = np.mean(crossings, axis=1, dtype=np.float64)

    power_sum = np.sum(power, axis=1)
    spectral_centroid = np.divide(
        np.sum(power * frequencies[np.newaxis, :], axis=1),
        power_sum,
        out=np.zeros_like(power_sum),
        where=power_sum > amin,
    )

    arithmetic_mean = np.mean(power, axis=1)
    geometric_mean = np.exp(np.mean(np.log(np.maximum(power, amin)), axis=1))
    spectral_flatness = np.divide(
        geometric_mean,
        arithmetic_mean,
        out=np.zeros_like(arithmetic_mean),
        where=arithmetic_mean > amin,
    )
    spectral_flatness = np.clip(spectral_flatness, 0.0, 1.0)

    magnitude_sum = np.sum(magnitude, axis=1, keepdims=True)
    normalized_magnitude = np.divide(
        magnitude,
        magnitude_sum,
        out=np.zeros_like(magnitude),
        where=magnitude_sum > amin,
    )

    spectral_flux = np.zeros(frames.shape[0], dtype=np.float64)
    if frames.shape[0] > 1:
        positive_difference = np.maximum(
            normalized_magnitude[1:] - normalized_magnitude[:-1],
            0.0,
        )
        spectral_flux[1:] = np.sqrt(
            np.sum(np.square(positive_difference), axis=1)
        )

    return AcousticFeatureResult(
        rms=rms,
        zero_crossing_rate=zero_crossing_rate,
        spectral_centroid=spectral_centroid,
        spectral_flatness=spectral_flatness,
        spectral_flux=spectral_flux,
    )

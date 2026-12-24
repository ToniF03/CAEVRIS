
"""Audio signal monitoring and measurement utilities."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class AudioMetrics:
    """Store the measured properties of an audio block."""

    rms: float
    peak: float
    dbfs: float
    clipping_samples: int
    clipping_ratio: float
    is_silent: bool
    sample_count: int


class AudioMonitor:
    """Analyze audio blocks and calculate basic signal metrics."""

    def __init__(
        self,
        silence_threshold_dbfs: float = -60.0,
        clipping_threshold: float = 0.999,
    ) -> None:
        """Initialize the monitor with silence and clipping thresholds.

        Args:
            silence_threshold_dbfs: RMS threshold below which a block
                is classified as silent.
            clipping_threshold: Absolute sample amplitude at which
                a sample is classified as clipped.

        Raises:
            ValueError: If either threshold is outside its valid range.
        """
        if silence_threshold_dbfs > 0:
            raise ValueError("Silence threshold must not exceed 0 dBFS.")

        if not 0.0 < clipping_threshold <= 1.0:
            raise ValueError(
                "Clipping threshold must be greater than 0 and at most 1."
            )

        self.silence_threshold_dbfs = silence_threshold_dbfs
        self.clipping_threshold = clipping_threshold

    def analyze(
        self,
        audio: npt.ArrayLike,
    ) -> AudioMetrics:
        """Analyze an audio block and return its signal metrics.

        Supports mono arrays with shape (samples,) and multichannel
        arrays with shape (samples, channels).

        Args:
            audio: Normalized audio samples in the range [-1.0, 1.0].

        Raises:
            ValueError: If the input is empty, non-finite, or has
                an unsupported number of dimensions.
        """
        samples = np.asarray(audio, dtype=np.float64)

        if samples.size == 0:
            raise ValueError("Audio block must not be empty.")

        if samples.ndim not in (1, 2):
            raise ValueError(
                "Audio must be a one-dimensional or two-dimensional array."
            )

        if not np.all(np.isfinite(samples)):
            raise ValueError("Audio contains NaN or infinite values.")

        absolute_samples = np.abs(samples)

        rms = float(np.sqrt(np.mean(np.square(samples))))
        peak = float(np.max(absolute_samples))

        if rms == 0.0:
            dbfs = float("-inf")
        else:
            dbfs = float(20.0 * np.log10(rms))

        clipping_mask = absolute_samples >= self.clipping_threshold
        clipping_samples = int(np.count_nonzero(clipping_mask))
        clipping_ratio = float(clipping_samples / samples.size)

        return AudioMetrics(
            rms=rms,
            peak=peak,
            dbfs=dbfs,
            clipping_samples=clipping_samples,
            clipping_ratio=clipping_ratio,
            is_silent=dbfs < self.silence_threshold_dbfs,
            sample_count=int(samples.size),
        )

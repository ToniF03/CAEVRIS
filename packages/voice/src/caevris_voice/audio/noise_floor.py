
"""Adaptive background noise estimation."""

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class NoiseFloorResult:
    """Represent the result of a noise floor estimation step."""

    noise_floor_dbfs: float | None
    updated: bool
    initialized: bool


class NoiseFloorEstimator:
    """Estimate background noise using an energy-based EWMA."""

    def __init__(
        self,
        alpha: float = 0.1,
        initial_noise_floor_dbfs: float | None = None,
    ) -> None:
        """Initialize the estimator.

        Args:
            alpha: Weight of the newest measurement, between 0 and 1.
            initial_noise_floor_dbfs: Optional starting estimate.

        Raises:
            ValueError: If alpha or the initial estimate is invalid.
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError("Alpha must be greater than 0 and at most 1.")

        if initial_noise_floor_dbfs is not None:
            if (
                not math.isfinite(initial_noise_floor_dbfs)
                or initial_noise_floor_dbfs > 0.0
            ):
                raise ValueError(
                    "Initial noise floor must be finite and at most 0 dBFS."
                )

        self.alpha = alpha

        self._noise_power: float | None = None

        if initial_noise_floor_dbfs is not None:
            self._noise_power = 10.0 ** (
                initial_noise_floor_dbfs / 10.0
            )

    @property
    def is_initialized(self) -> bool:
        """Return whether a noise floor estimate is available."""
        return self._noise_power is not None

    @property
    def noise_floor_dbfs(self) -> float | None:
        """Return the current noise floor estimate in dBFS."""
        if self._noise_power is None:
            return None

        if self._noise_power == 0.0:
            return float("-inf")

        return 10.0 * math.log10(self._noise_power)

    def update(
        self,
        dbfs: float,
        speech_active: bool = False,
    ) -> NoiseFloorResult:
        """Update the noise floor using a new audio measurement.

        The estimate is frozen while speech is active.

        Args:
            dbfs: Measured audio level in dBFS.
            speech_active: Whether the VAD currently detects speech.

        Returns:
            The current estimate and whether it was updated.

        Raises:
            ValueError: If the measurement is invalid.
        """
        if math.isnan(dbfs) or dbfs > 0.0 or dbfs == float("inf"):
            raise ValueError("Measurement must be a valid dBFS value.")

        if speech_active:
            return NoiseFloorResult(
                noise_floor_dbfs=self.noise_floor_dbfs,
                updated=False,
                initialized=self.is_initialized,
            )

        measurement_power = (
            0.0 if dbfs == float("-inf") else 10.0 ** (dbfs / 10.0)
        )

        if self._noise_power is None:
            self._noise_power = measurement_power
        else:
            self._noise_power = (
                self.alpha * measurement_power
                + (1.0 - self.alpha) * self._noise_power
            )

        return NoiseFloorResult(
            noise_floor_dbfs=self.noise_floor_dbfs,
            updated=True,
            initialized=True,
        )

    def reset(self) -> None:
        """Clear the current noise floor estimate."""
        self._noise_power = None

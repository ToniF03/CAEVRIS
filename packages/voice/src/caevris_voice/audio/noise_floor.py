"""Adaptive background noise estimation with robust upward tracking."""

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class NoiseFloorResult:
    """Represent the result of a noise floor estimation step."""

    noise_floor_dbfs: float | None
    updated: bool
    initialized: bool


class NoiseFloorEstimator:
    """Track background energy while limiting the influence of loud outliers.

    The estimator operates in linear power because averaging dB values
    directly does not correspond to averaging signal energy. Downward changes
    use ``alpha`` so the estimate can follow a quieter environment quickly.
    Upward changes use the smaller ``alpha_up`` and are limited to
    ``max_rise_db`` above the current estimate for each update.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        initial_noise_floor_dbfs: float | None = None,
        *,
        alpha_up: float = 0.001,
        max_rise_db: float = 12.0,
    ) -> None:
        """Initialize the robust noise floor estimator.

        Args:
            alpha: Adaptation factor for measurements below the current floor.
            initial_noise_floor_dbfs: Optional starting estimate in dBFS.
            alpha_up: Slower adaptation factor for measurements above the floor.
            max_rise_db: Maximum amount by which one upward measurement may
                exceed the current estimate before it is clipped.

        Raises:
            ValueError: If an adaptation factor or configuration is invalid.
        """
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("Alpha must be finite and in the interval (0, 1].")
        if not math.isfinite(alpha_up) or not 0.0 < alpha_up <= 1.0:
            raise ValueError(
                "Alpha_up must be finite and in the interval (0, 1]."
            )
        if not math.isfinite(max_rise_db) or max_rise_db <= 0.0:
            raise ValueError("Max rise must be finite and positive.")

        if initial_noise_floor_dbfs is not None:
            if (
                not math.isfinite(initial_noise_floor_dbfs)
                or initial_noise_floor_dbfs > 0.0
            ):
                raise ValueError(
                    "Initial noise floor must be finite and at most 0 dBFS."
                )

        self.alpha = alpha
        self.alpha_up = alpha_up
        self.max_rise_db = max_rise_db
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
        """Update the noise estimate from one block-level dBFS measurement.

        Speech-active measurements are ignored. Upward measurements are
        clipped relative to the current estimate and use ``alpha_up``;
        downward measurements use ``alpha``.

        Args:
            dbfs: Measured block level in dBFS. Negative infinity represents
                digital silence.
            speech_active: Whether the caller knows speech is active.

        Returns:
            The current estimate and whether this call changed it.

        Raises:
            ValueError: If the measurement is NaN, positive, or positive
                infinity.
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
            return NoiseFloorResult(
                noise_floor_dbfs=self.noise_floor_dbfs,
                updated=True,
                initialized=True,
            )

        current_dbfs = self.noise_floor_dbfs
        if current_dbfs == float("-inf"):
            # A finite measurement can initialize recovery from exact digital
            # silence because a dB-relative upward limit is undefined at zero.
            self._noise_power = measurement_power
        elif dbfs > current_dbfs:
            limited_dbfs = min(dbfs, current_dbfs + self.max_rise_db)
            limited_power = 10.0 ** (limited_dbfs / 10.0)
            self._noise_power = (
                self.alpha_up * limited_power
                + (1.0 - self.alpha_up) * self._noise_power
            )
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

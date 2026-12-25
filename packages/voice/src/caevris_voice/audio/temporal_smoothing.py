"""Causal temporal smoothing for frame-level CAEVRIS activity candidates."""

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class TemporalSmoothingResult:
    """Describe one raw candidate and its temporally smoothed decision."""

    raw_candidate: bool
    smoothed_candidate: bool
    positive_frames: int
    negative_frames: int
    window_size: int


class TemporalSmoother:
    """Suppress brief candidate flicker with a causal sliding-window vote.

    The smoother does not classify audio. It receives one boolean candidate
    per feature frame and stabilizes that sequence before the VAD state machine
    consumes it. Activation and release use separate vote ratios, allowing
    asymmetric behavior without introducing future-frame look-ahead.
    """

    def __init__(
        self,
        window_size: int = 5,
        activation_ratio: float = 0.6,
        release_ratio: float = 0.6,
    ) -> None:
        """Initialize the sliding vote window and transition ratios.

        Args:
            window_size: Number of recent frames considered for each decision.
            activation_ratio: Positive-vote fraction needed to activate.
            release_ratio: Negative-vote fraction needed to deactivate.

        Raises:
            ValueError: If the window or ratios are invalid.
        """
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise ValueError("window_size must be an integer.")
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        if not math.isfinite(activation_ratio) or not 0 < activation_ratio <= 1:
            raise ValueError("activation_ratio must be in the interval (0, 1].")
        if not math.isfinite(release_ratio) or not 0 < release_ratio <= 1:
            raise ValueError("release_ratio must be in the interval (0, 1].")

        self.window_size = window_size
        self.activation_ratio = float(activation_ratio)
        self.release_ratio = float(release_ratio)
        self._history: deque[bool] = deque(maxlen=window_size)
        self._active = False

    @property
    def is_active(self) -> bool:
        """Return the current smoothed candidate state."""
        return self._active

    def process(self, candidate: bool) -> TemporalSmoothingResult:
        """Add one raw candidate and return the stabilized decision.

        Args:
            candidate: Raw frame-level speech candidate.

        Returns:
            Vote counts and the resulting smoothed candidate.

        Raises:
            TypeError: If candidate is not a boolean.
        """
        if not isinstance(candidate, bool):
            raise TypeError("candidate must be a bool.")

        self._history.append(candidate)
        positive_frames = sum(self._history)
        negative_frames = len(self._history) - positive_frames
        required_positive = math.ceil(self.window_size * self.activation_ratio)
        required_negative = math.ceil(self.window_size * self.release_ratio)

        if not self._active and positive_frames >= required_positive:
            self._active = True
        elif self._active and negative_frames >= required_negative:
            self._active = False

        return TemporalSmoothingResult(
            raw_candidate=candidate,
            smoothed_candidate=self._active,
            positive_frames=positive_frames,
            negative_frames=negative_frames,
            window_size=len(self._history),
        )

    def reset(self) -> None:
        """Clear the vote history and return to the inactive state."""
        self._history.clear()
        self._active = False

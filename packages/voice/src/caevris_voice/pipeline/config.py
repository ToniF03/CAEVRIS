"""Configuration for microphone processing and speech segmentation."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Define timing and buffer behavior for the first pipeline version."""
    calibration_seconds: float = 1.0
    poll_interval_seconds: float = 0.01
    pre_roll_seconds: float = 0.25
    max_segment_seconds: float = 15.0

    def validate(self) -> None:
        """Validate all pipeline timing values."""
        values = (
            self.calibration_seconds,
            self.poll_interval_seconds,
            self.pre_roll_seconds,
            self.max_segment_seconds,
        )
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Pipeline timing values must be finite and positive.")
        if self.pre_roll_seconds >= self.max_segment_seconds:
            raise ValueError("Pre-roll must be shorter than the maximum segment.")

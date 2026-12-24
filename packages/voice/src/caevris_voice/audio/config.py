
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Configuration for the CAEVRIS audio pipeline."""

    sample_rate: int = 16_000
    channels: int = 1

    # Internal audio representation
    dtype: str = "float32"

    # Audio capture
    block_size: int = 320  # 20 ms at 16 kHz

    # Buffer configuration
    ring_buffer_seconds: float = 3.0
    analysis_window_seconds: float = 1.0

    @property
    def ring_buffer_samples(self) -> int:
        """Return the number of samples in the ring buffer."""
        return int(
            self.sample_rate * self.ring_buffer_seconds
        )

    @property
    def analysis_window_samples(self) -> int:
        """Return the number of samples in the analysis window."""
        return int(
            self.sample_rate * self.analysis_window_seconds
        )

    @property
    def block_duration_ms(self) -> float:
        """Return the audio block duration in milliseconds."""
        return (
            self.block_size / self.sample_rate
        ) * 1000

    def validate(self) -> None:
        """Validate that the audio configuration is usable."""
        if self.sample_rate <= 0:
            raise ValueError("Invalid sample rate")

        if self.channels != 1:
            raise ValueError("V0.1 supports mono audio only")

        if self.block_size <= 0:
            raise ValueError("Block size must be positive")

        if self.ring_buffer_seconds <= 0:
            raise ValueError("Ring buffer duration must be positive")

        if self.analysis_window_seconds <= 0:
            raise ValueError("Analysis window must be positive")

        if self.analysis_window_samples > self.ring_buffer_samples:
            raise ValueError(
                "Analysis window cannot exceed ring buffer capacity"
            )

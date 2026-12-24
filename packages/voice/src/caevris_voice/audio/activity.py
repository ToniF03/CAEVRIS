"""Temporal voice activity detection based on audio energy."""

from dataclasses import dataclass
from enum import Enum

from caevris_voice.audio.monitor import AudioMetrics


class ActivityState(str, Enum):
    """Represent the current voice activity detection state."""

    IDLE = "idle"
    STARTING = "starting"
    ACTIVE = "active"
    STOPPING = "stopping"


@dataclass(frozen=True, slots=True)
class ActivityResult:
    """Describe the voice activity state after processing an audio block."""

    state: ActivityState
    is_speech: bool
    speech_started: bool
    speech_ended: bool


class AudioActivityDetector:
    """Detect speech-like activity using energy thresholds and timing."""

    def __init__(
        self,
        sample_rate: int = 16000,
        start_threshold_dbfs: float = -40.0,
        stop_threshold_dbfs: float = -48.0,
        min_speech_duration: float = 0.15,
        min_silence_duration: float = 0.5,
    ) -> None:
        """Initialize the detector with thresholds and timing parameters.

        Args:
            sample_rate: Audio sample rate in samples per second.
            start_threshold_dbfs: Energy threshold required to start speech.
            stop_threshold_dbfs: Energy threshold used to detect silence.
            min_speech_duration: Minimum continuous duration above the
                start threshold before speech is confirmed.
            min_silence_duration: Minimum continuous duration below the
                stop threshold before speech is considered finished.

        Raises:
            ValueError: If the configuration contains invalid values.
        """
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        if stop_threshold_dbfs >= start_threshold_dbfs:
            raise ValueError(
                "Stop threshold must be lower than start threshold."
            )

        if start_threshold_dbfs > 0:
            raise ValueError("Start threshold must not exceed 0 dBFS.")

        if min_speech_duration <= 0 or min_silence_duration <= 0:
            raise ValueError("Detection durations must be positive.")

        self.sample_rate = sample_rate
        self.start_threshold_dbfs = start_threshold_dbfs
        self.stop_threshold_dbfs = stop_threshold_dbfs
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration

        self.state = ActivityState.IDLE
        self._speech_duration = 0.0
        self._silence_duration = 0.0

    def process(self, metrics: AudioMetrics) -> ActivityResult:
        """Process one audio block and update the detection state.

        Args:
            metrics: Audio measurements calculated by AudioMonitor.

        Returns:
            The updated state and speech transition events.
        """
        block_duration = metrics.sample_count / self.sample_rate

        if block_duration <= 0:
            raise ValueError("Audio block must contain samples.")

        speech_started = False
        speech_ended = False

        if self.state == ActivityState.IDLE:
            if metrics.dbfs >= self.start_threshold_dbfs:
                self.state = ActivityState.STARTING
                self._speech_duration = block_duration

                if self._speech_duration >= self.min_speech_duration:
                    self.state = ActivityState.ACTIVE
                    speech_started = True

        elif self.state == ActivityState.STARTING:
            if metrics.dbfs >= self.start_threshold_dbfs:
                self._speech_duration += block_duration

                if self._speech_duration >= self.min_speech_duration:
                    self.state = ActivityState.ACTIVE
                    speech_started = True
            else:
                self.state = ActivityState.IDLE
                self._speech_duration = 0.0

        elif self.state == ActivityState.ACTIVE:
            if metrics.dbfs < self.stop_threshold_dbfs:
                self.state = ActivityState.STOPPING
                self._silence_duration = block_duration

                if self._silence_duration >= self.min_silence_duration:
                    self.state = ActivityState.IDLE
                    speech_ended = True
                    self._reset_durations()

        elif self.state == ActivityState.STOPPING:
            if metrics.dbfs >= self.stop_threshold_dbfs:
                self.state = ActivityState.ACTIVE
                self._silence_duration = 0.0
            else:
                self._silence_duration += block_duration

                if self._silence_duration >= self.min_silence_duration:
                    self.state = ActivityState.IDLE
                    speech_ended = True
                    self._reset_durations()

        is_speech = self.state in (
            ActivityState.ACTIVE,
            ActivityState.STOPPING,
        )

        return ActivityResult(
            state=self.state,
            is_speech=is_speech,
            speech_started=speech_started,
            speech_ended=speech_ended,
        )
        
        
    def set_thresholds(
        self,
        start_threshold_dbfs: float,
        stop_threshold_dbfs: float,
    ) -> None:
        """Update the speech detection thresholds at runtime.

        Args:
            start_threshold_dbfs: Threshold required to start speech.
            stop_threshold_dbfs: Threshold used to detect silence.

        Raises:
            ValueError: If the thresholds are invalid.
        """
        if not (
            -float("inf") < stop_threshold_dbfs < start_threshold_dbfs <= 0.0
        ):
            raise ValueError(
                "Thresholds must satisfy stop < start <= 0 dBFS."
            )

        self.start_threshold_dbfs = start_threshold_dbfs
        self.stop_threshold_dbfs = stop_threshold_dbfs


    def reset(self) -> None:
        """Reset the detector to its initial idle state."""
        self.state = ActivityState.IDLE
        self._reset_durations()

    def _reset_durations(self) -> None:
        """Clear the accumulated speech and silence durations."""
        self._speech_duration = 0.0
        self._silence_duration = 0.0

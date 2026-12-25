"""Immutable event payloads emitted by the pipeline controller."""
from dataclasses import dataclass
from enum import Enum
import numpy as np
from numpy.typing import NDArray
from caevris_voice.pipeline.state import PipelineState

class PipelineEventType(str, Enum):
    """Identify externally observable pipeline events."""
    STATE_CHANGED = "state_changed"
    CALIBRATION_COMPLETED = "calibration_completed"
    SPEECH_STARTED = "speech_started"
    SPEECH_ENDED = "speech_ended"
    BUFFER_OVERRUN = "buffer_overrun"
    ERROR = "error"

@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """Contain a contiguous mono speech segment and its capture metadata."""
    audio: NDArray[np.float32]
    sample_rate: int
    start_sample: int
    end_sample: int

    @property
    def duration_seconds(self) -> float:
        """Return the segment duration in seconds."""
        return self.audio.size / self.sample_rate

@dataclass(frozen=True, slots=True)
class PipelineEvent:
    """Carry a typed event and its optional payload."""
    type: PipelineEventType
    state: PipelineState
    payload: object | None = None

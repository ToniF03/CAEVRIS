"""Lifecycle states for the CAEVRIS audio pipeline."""
from enum import Enum

class PipelineState(str, Enum):
    """Represent the controller lifecycle."""
    STOPPED = "stopped"
    CALIBRATING = "calibrating"
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ERROR = "error"

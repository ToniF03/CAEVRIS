"""Protocols for replaceable wake-word and speech-recognition backends."""
from typing import Protocol
import numpy as np
from numpy.typing import NDArray

class WakeWordDetector(Protocol):
    """Define the interface expected from a future CAEVRIS wake-word model."""
    def process(self, audio: NDArray[np.float32], sample_rate: int) -> bool:
        """Return whether the supplied audio contains the configured wake word."""
        ...

class SpeechRecognizer(Protocol):
    """Define the interface expected from a future STT implementation."""
    def transcribe(self, audio: NDArray[np.float32], sample_rate: int) -> str:
        """Return a transcription for one completed speech segment."""
        ...

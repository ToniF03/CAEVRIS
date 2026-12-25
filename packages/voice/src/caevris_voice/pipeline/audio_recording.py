"""Thread-safe WAV recording for raw CAEVRIS microphone diagnostics."""

from __future__ import annotations

from pathlib import Path
import threading
import wave

import numpy as np
from numpy.typing import ArrayLike


class WavAudioRecorder:
    """Stream mono floating-point microphone chunks into a PCM16 WAV file."""

    def __init__(self, path: str | Path, sample_rate: int) -> None:
        """Create a mono PCM16 WAV recorder and its parent directory."""
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self._file = wave.open(str(self.path), "wb")
        self._file.setnchannels(1)
        self._file.setsampwidth(2)
        self._file.setframerate(self.sample_rate)
        self._lock = threading.Lock()
        self._closed = False
        self.samples_written = 0
        self.clipped_samples = 0

    def write(self, audio: ArrayLike, sample_start: int | None = None) -> None:
        """Append finite mono float audio, clipping safely to PCM16 range."""
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("audio must be a one-dimensional mono array")
        if not np.all(np.isfinite(samples)):
            raise ValueError("audio must contain only finite samples")
        if sample_start is not None and sample_start < 0:
            raise ValueError("sample_start must be non-negative")
        clipped = np.clip(samples, -1.0, 1.0)
        pcm = np.rint(clipped * 32767.0).astype("<i2", copy=False)
        with self._lock:
            if self._closed:
                raise RuntimeError("recorder is already closed")
            self._file.writeframesraw(pcm.tobytes())
            self.samples_written += int(samples.size)
            self.clipped_samples += int(np.count_nonzero(samples != clipped))

    def close(self) -> None:
        """Finalize the WAV header and close the output file exactly once."""
        with self._lock:
            if not self._closed:
                self._file.close()
                self._closed = True

    def __enter__(self) -> "WavAudioRecorder":
        """Return this recorder for context-manager use."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Finalize the WAV file when leaving its context."""
        self.close()

"""Thread-safe, sample-aligned WAV recording for CAEVRIS diagnostics."""

from __future__ import annotations

from pathlib import Path
import threading
import wave

import numpy as np
from numpy.typing import ArrayLike


class WavAudioRecorder:
    """Write mono float32 chunks to PCM16 WAV while preserving sample positions.

    If the ring buffer reports a gap, zero samples are inserted so that WAV
    sample indices remain aligned with the pipeline's absolute sample clock.
    Overlapping chunks are trimmed rather than duplicated.
    """

    def __init__(self, path: str | Path, sample_rate: int) -> None:
        """Create a mono PCM16 WAV recorder and its parent directory."""
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise TypeError("sample_rate must be an integer")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self._file = wave.open(str(self.path), "wb")
        self._file.setnchannels(1)
        self._file.setsampwidth(2)
        self._file.setframerate(sample_rate)
        self._lock = threading.RLock()
        self._closed = False
        self._samples_written = 0
        self._clipped_samples = 0
        self._inserted_silence_samples = 0
        self._trimmed_overlap_samples = 0

    @property
    def samples_written(self) -> int:
        """Return the number of samples physically written to the WAV file."""
        with self._lock:
            return self._samples_written

    @property
    def clipped_samples(self) -> int:
        """Return the number of source samples clipped to the PCM range."""
        with self._lock:
            return self._clipped_samples

    @property
    def inserted_silence_samples(self) -> int:
        """Return the number of zero samples inserted to fill timeline gaps."""
        with self._lock:
            return self._inserted_silence_samples

    @property
    def trimmed_overlap_samples(self) -> int:
        """Return the number of duplicate overlapping samples discarded."""
        with self._lock:
            return self._trimmed_overlap_samples

    def write(self, audio: ArrayLike, sample_start: int | None = None) -> None:
        """Append one mono chunk at its absolute sample position.

        Missing timeline samples are represented by digital silence. If a
        chunk overlaps already written audio, the duplicate prefix is removed.
        """
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("audio must be a one-dimensional mono array")
        if not np.all(np.isfinite(samples)):
            raise ValueError("audio must contain only finite samples")
        if sample_start is not None:
            if isinstance(sample_start, bool) or not isinstance(sample_start, int):
                raise TypeError("sample_start must be an integer or None")
            if sample_start < 0:
                raise ValueError("sample_start must be non-negative")

        with self._lock:
            if self._closed:
                raise RuntimeError("recorder is already closed")
            if sample_start is not None:
                gap = sample_start - self._samples_written
                if gap > 0:
                    self._write_pcm(np.zeros(gap, dtype=np.float32))
                    self._inserted_silence_samples += gap
                    samples = samples
                elif gap < 0:
                    overlap = min(-gap, int(samples.size))
                    self._trimmed_overlap_samples += overlap
                    samples = samples[overlap:]
            self._write_pcm(samples)

    def _write_pcm(self, samples: np.ndarray) -> None:
        """Convert one finite float32 vector to little-endian PCM16 and append."""
        if samples.size == 0:
            return
        clipped = np.clip(samples, -1.0, 1.0)
        pcm = np.rint(clipped * 32767.0).astype("<i2", copy=False)
        self._file.writeframesraw(pcm.tobytes())
        self._samples_written += int(samples.size)
        self._clipped_samples += int(np.count_nonzero(samples != clipped))

    def close(self) -> None:
        """Finalize the WAV header and close the output file exactly once."""
        with self._lock:
            if not self._closed:
                self._file.close()
                self._closed = True

    def __enter__(self) -> "WavAudioRecorder":
        """Return this recorder for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Finalize the WAV file when leaving its context."""
        self.close()

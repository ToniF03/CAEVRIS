"""Utilities for recording frame-level VAD diagnostics as JSON Lines."""

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import TextIO
import wave

import numpy as np
from numpy.typing import NDArray


class VADDiagnosticsWriter:
    """Write one VAD diagnostic record per line to a UTF-8 JSONL file."""

    def __init__(self, path: str | Path) -> None:
        """Open the target file, creating parent directories if necessary."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("w", encoding="utf-8", newline="\n")
        self._frame_index = 0

    def write(self, diagnostic: object) -> None:
        """Serialize one dataclass diagnostic and add a monotonic frame index."""
        if not is_dataclass(diagnostic):
            raise TypeError("diagnostic must be a dataclass instance")
        record = asdict(diagnostic)
        state = record.get("state")
        if hasattr(state, "value"):
            record["state"] = state.value
        record["frame_index"] = self._frame_index
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._frame_index += 1

    def close(self) -> None:
        """Flush and close the diagnostics file safely."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "VADDiagnosticsWriter":
        """Return this writer for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close the diagnostics file when leaving its context."""
        self.close()


class WavAudioRecorder:
    """Record mono float32 microphone chunks as a PCM16 WAV file."""

    def __init__(self, path: str | Path, sample_rate: int) -> None:
        """Create a mono PCM16 WAV recorder at the supplied sample rate."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self._wave = wave.open(str(self.path), "wb")
        self._wave.setnchannels(1)
        self._wave.setsampwidth(2)
        self._wave.setframerate(sample_rate)
        self._closed = False
        self.samples_written = 0

    def write(self, samples: NDArray[np.float32], start_sample: int) -> None:
        """Append one finite mono float32 chunk to the WAV recording."""
        if self._closed:
            raise RuntimeError("Recorder is closed")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Audio chunks must be one-dimensional mono arrays")
        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio chunks must contain only finite samples")
        pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        self._wave.writeframesraw(pcm.tobytes())
        self.samples_written += int(audio.size)

    def close(self) -> None:
        """Finalize the WAV header and close the output file."""
        if not self._closed:
            self._wave.close()
            self._closed = True

    def __enter__(self) -> "WavAudioRecorder":
        """Return this recorder for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Finalize the WAV file when leaving its context."""
        self.close()

"""Continuous local microphone capture for environmental audio datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
import wave

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    """Configure one mono PCM16 capture session."""

    sample_rate: int = 16_000
    channels: int = 1
    block_size: int = 320
    queue_blocks: int = 512
    device_index: int | None = None
    dtype: str = "float32"

    def validate(self) -> None:
        """Reject capture settings that cannot be handled safely."""
        if self.sample_rate <= 0 or self.channels != 1 or self.block_size <= 0:
            raise ValueError("Capture requires positive rate/block size and mono audio.")
        if self.queue_blocks < 4:
            raise ValueError("queue_blocks must be at least 4.")
        if self.dtype != "float32":
            raise ValueError("V0.1 supports float32 input only.")


@dataclass(frozen=True, slots=True)
class CaptureResult:
    """Describe the WAV file and integrity metrics of a completed session."""

    wav_path: Path
    metadata_path: Path
    sample_rate: int
    sample_count: int
    duration_seconds: float
    dropped_blocks: int
    checksum_sha256: str


class EnvironmentalAudioCollector:
    """Record continuous microphone audio without running or changing the VAD."""

    def __init__(self, config: CaptureConfig | None = None) -> None:
        """Initialize capture configuration and thread coordination state."""
        self.config = config or CaptureConfig()
        self.config.validate()
        self._queue: queue.Queue[NDArray[np.float32] | None] = queue.Queue(
            maxsize=self.config.queue_blocks
        )
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._stream = None
        self._wav_file: wave.Wave_write | None = None
        self._sample_count = 0
        self._dropped_blocks = 0
        self._callback_errors = 0
        self._error: BaseException | None = None
        self._started_at: str | None = None
        self._started_monotonic: float | None = None
        self._output_path: Path | None = None

    @property
    def is_recording(self) -> bool:
        """Return whether the capture worker is active."""
        return self._worker is not None and self._worker.is_alive()

    def start(self, output_path: str | Path) -> None:
        """Start the writer worker and microphone stream.

        Raises:
            RuntimeError: If a capture is already active or audio support is absent.
        """
        if self.is_recording or self._stream is not None:
            raise RuntimeError("Capture is already active.")
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Audio support is missing; install caevris-voice[audio]."
            ) from exc

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._output_path = path
        self._sample_count = 0
        self._dropped_blocks = 0
        self._callback_errors = 0
        self._error = None
        self._stop_event.clear()
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._started_monotonic = time.monotonic()

        self._wav_file = wave.open(str(path), "wb")
        self._wav_file.setnchannels(1)
        self._wav_file.setsampwidth(2)
        self._wav_file.setframerate(self.config.sample_rate)

        self._worker = threading.Thread(
            target=self._writer_loop,
            name="caevris-environmental-writer",
            daemon=True,
        )
        self._worker.start()

        def audio_callback(indata, frames, time_info, status) -> None:
            """Copy callback audio into a bounded queue without disk I/O."""
            if status:
                self._callback_errors += 1
            block = np.asarray(indata[:, 0], dtype=np.float32).copy()
            try:
                self._queue.put_nowait(block)
            except queue.Full:
                self._dropped_blocks += 1

        self._stream = sd.InputStream(
            device=self.config.device_index,
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.config.block_size,
            callback=audio_callback,
        )
        try:
            self._stream.start()
        except BaseException:
            self._stop_event.set()
            self._queue.put(None)
            self._worker.join(timeout=3.0)
            self._stream.close()
            self._stream = None
            if self._wav_file is not None:
                self._wav_file.close()
                self._wav_file = None
            raise

    def _writer_loop(self) -> None:
        """Drain captured blocks to PCM16 WAV while tracking sample count."""
        try:
            while True:
                block = self._queue.get()
                if block is None:
                    break
                clipped = np.clip(block, -1.0, 1.0)
                pcm = np.round(clipped * 32767.0).astype("<i2")
                if self._wav_file is None:
                    raise RuntimeError("WAV writer was not initialized.")
                self._wav_file.writeframesraw(pcm.tobytes())
                self._sample_count += int(block.size)
        except BaseException as exc:
            self._error = exc
            self._stop_event.set()

    def stop(self) -> CaptureResult:
        """Stop capture, finalize WAV and write integrity metadata."""
        if self._stream is None or self._output_path is None:
            raise RuntimeError("No capture is active.")
        stream = self._stream
        self._stream = None
        stream.stop()
        stream.close()
        if self._worker is not None:
            if self._worker.is_alive():
                try:
                    self._queue.put(None, timeout=2.0)
                except queue.Full as exc:
                    raise TimeoutError(
                        "Audio writer queue remained full while stopping."
                    ) from exc
            self._worker.join(timeout=10.0)
            if self._worker.is_alive():
                raise TimeoutError("Audio writer did not finish within 10 seconds.")
        if self._wav_file is not None:
            self._wav_file.close()
            self._wav_file = None
        if self._error is not None:
            raise RuntimeError("Audio writer failed.") from self._error

        wav_path = self._output_path
        digest = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        duration = self._sample_count / self.config.sample_rate
        metadata_path = wav_path.with_suffix(".json")
        metadata = {
            "schema_version": 1,
            "started_at_utc": self._started_at,
            "sample_rate": self.config.sample_rate,
            "channels": 1,
            "sample_format": "pcm_s16le",
            "sample_count": self._sample_count,
            "duration_seconds": duration,
            "dropped_blocks": self._dropped_blocks,
            "callback_status_count": self._callback_errors,
            "checksum_sha256": digest,
            "device_index": self.config.device_index,
            "integrity_warning": (
                "Audio blocks were dropped by the capture queue."
                if self._dropped_blocks else None
            ),
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._worker = None
        return CaptureResult(
            wav_path=wav_path,
            metadata_path=metadata_path,
            sample_rate=self.config.sample_rate,
            sample_count=self._sample_count,
            duration_seconds=duration,
            dropped_blocks=self._dropped_blocks,
            checksum_sha256=digest,
        )

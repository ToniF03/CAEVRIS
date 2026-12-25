"""Asynchronous playback of validated CAEVRIS TTS audio."""

from __future__ import annotations

from enum import Enum
from threading import Event, Lock, Thread
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from caevris_voice.wakenet.tts import TTSResult


class PlaybackState(str, Enum):
    """Represent the lifecycle state of the playback engine."""

    IDLE = "idle"
    PLAYING = "playing"
    STOPPING = "stopping"
    CLOSED = "closed"


class PlaybackError(RuntimeError):
    """Raise when audio playback cannot be started or completed."""


class AudioOutputBackend(Protocol):
    """Define the minimal backend contract required by PlaybackEngine."""

    def play(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        device: int | str | None,
        volume: float,
        stop_event: Event,
    ) -> None:
        """Play mono float32 audio until completion or cancellation."""
        ...


class SoundDeviceOutputBackend:
    """Play audio through PortAudio using the optional sounddevice package."""

    def __init__(self, chunk_duration_ms: float = 50.0) -> None:
        """Configure the maximum audio chunk duration used for cancellation."""
        if not np.isfinite(chunk_duration_ms) or chunk_duration_ms <= 0:
            raise ValueError("chunk_duration_ms must be finite and positive")
        self.chunk_duration_ms = float(chunk_duration_ms)

    def play(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        device: int | str | None,
        volume: float,
        stop_event: Event,
    ) -> None:
        """Write mono audio in short chunks so stop requests are responsive."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise PlaybackError(
                "Audio playback requires sounddevice. "
                "Install the 'audio' extra for caevris-voice."
            ) from exc

        chunk_size = max(1, round(sample_rate * self.chunk_duration_ms / 1000.0))
        with sd.OutputStream(
            device=device,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        ) as stream:
            for start in range(0, audio.size, chunk_size):
                if stop_event.is_set():
                    break
                chunk = np.asarray(audio[start : start + chunk_size] * volume,
                                   dtype=np.float32)
                np.clip(chunk, -1.0, 1.0, out=chunk)
                stream.write(chunk.reshape(-1, 1))


class PlaybackEngine:
    """Play TTS results asynchronously through a replaceable audio backend.

    A single playback may run at a time. Cancellation is cooperative: the
    backend checks the stop event between short output chunks.
    """

    def __init__(
        self,
        *,
        device: int | str | None = None,
        volume: float = 1.0,
        backend: AudioOutputBackend | None = None,
    ) -> None:
        """Initialize playback configuration and the worker lifecycle."""
        self._validate_volume(volume)
        self.device = device
        self._volume = float(volume)
        self._backend = backend or SoundDeviceOutputBackend()
        self._state = PlaybackState.IDLE
        self._last_error: Exception | None = None
        self._stop_event = Event()
        self._finished_event = Event()
        self._finished_event.set()
        self._lock = Lock()
        self._thread: Thread | None = None

    @property
    def state(self) -> PlaybackState:
        """Return the current playback lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_playing(self) -> bool:
        """Return whether playback is active or stopping."""
        return self.state in (PlaybackState.PLAYING, PlaybackState.STOPPING)

    @property
    def last_error(self) -> Exception | None:
        """Return the most recent backend exception, if any."""
        with self._lock:
            return self._last_error

    @property
    def volume(self) -> float:
        """Return the current linear playback volume in the range [0, 1]."""
        with self._lock:
            return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        """Set the linear playback volume in the range [0, 1]."""
        self._validate_volume(value)
        with self._lock:
            if self._state is PlaybackState.CLOSED:
                raise PlaybackError("Playback engine is closed")
            self._volume = float(value)

    def play(self, result: TTSResult) -> None:
        """Start playing a validated TTS result on a background thread.

        Raises:
            TypeError: If result is not a TTSResult.
            PlaybackError: If the engine is closed or already busy.
        """
        if not isinstance(result, TTSResult):
            raise TypeError("result must be a validated TTSResult")
        if result.audio.ndim != 1 or result.audio.size == 0:
            raise ValueError("TTS audio must be non-empty mono audio")
        if result.sample_rate <= 0:
            raise ValueError("TTS sample rate must be positive")

        audio = np.array(result.audio, dtype=np.float32, copy=True)
        if not np.isfinite(audio).all():
            raise ValueError("TTS audio must contain only finite samples")
        if np.any(audio < -1.0) or np.any(audio > 1.0):
            raise ValueError("TTS audio samples must be within [-1.0, 1.0]")

        with self._lock:
            if self._state is PlaybackState.CLOSED:
                raise PlaybackError("Playback engine is closed")
            if self._state in (PlaybackState.PLAYING, PlaybackState.STOPPING):
                raise PlaybackError("Playback is already active")

            self._last_error = None
            self._stop_event.clear()
            self._finished_event.clear()
            self._state = PlaybackState.PLAYING
            playback_volume = self._volume
            self._thread = Thread(
                target=self._run_playback,
                args=(audio, result.sample_rate, playback_volume),
                name="caevris-audio-playback",
                daemon=True,
            )
            self._thread.start()

    def stop(self, *, wait: bool = True, timeout: float | None = 2.0) -> bool:
        """Request cancellation and optionally wait for the worker to finish.

        Returns:
            True if the worker has finished, otherwise False.
        """
        with self._lock:
            if self._state is PlaybackState.CLOSED:
                return True
            if self._state is PlaybackState.IDLE:
                return True
            self._state = PlaybackState.STOPPING
            self._stop_event.set()

        if not wait:
            return False
        return self.wait(timeout=timeout)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the current playback to finish or reach the timeout."""
        if timeout is not None and (not np.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be finite and non-negative")
        return self._finished_event.wait(timeout)

    def close(self, *, timeout: float | None = 2.0) -> bool:
        """Stop playback and permanently close this engine instance."""
        finished = self.stop(wait=True, timeout=timeout)
        if not finished:
            return False
        with self._lock:
            self._state = PlaybackState.CLOSED
        return True

    def _run_playback(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        volume: float,
    ) -> None:
        """Execute backend playback and publish completion or failure."""
        error: Exception | None = None
        try:
            self._backend.play(
                audio=audio,
                sample_rate=sample_rate,
                device=self.device,
                volume=volume,
                stop_event=self._stop_event,
            )
        except Exception as exc:
            error = exc
        finally:
            with self._lock:
                self._last_error = error
                if self._state is not PlaybackState.CLOSED:
                    self._state = PlaybackState.IDLE
                self._finished_event.set()

    @staticmethod
    def _validate_volume(value: float) -> None:
        """Reject booleans, non-numeric values, and volume outside [0, 1]."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("volume must be a number")
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("volume must be finite and between 0.0 and 1.0")

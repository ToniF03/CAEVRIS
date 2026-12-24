
"""Real-time audio input stream for CAEVRIS."""

from threading import Lock

import numpy as np
import sounddevice as sd

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import AudioDevice
from caevris_voice.audio.ring_buffer import AudioRingBuffer


class AudioStream:
    """Capture microphone audio and forward samples to a ring buffer."""

    def __init__(
        self,
        config: AudioConfig,
        device: AudioDevice,
    ) -> None:
        """Initialize the audio stream and its internal state."""
        self.config = config
        self.device = device
        self.buffer = AudioRingBuffer(config.ring_buffer_samples)

        self._stream: sd.InputStream | None = None
        self._running = False
        self._lock = Lock()

        self._overflow_count = 0
        self._callback_error_count = 0

    @property
    def is_running(self) -> bool:
        """Return whether the audio stream is currently active."""
        return self._running

    @property
    def overflow_count(self) -> int:
        """Return the number of input buffer overflows."""
        return self._overflow_count

    @property
    def callback_error_count(self) -> int:
        """Return the number of callback status events."""
        return self._callback_error_count

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """Transfer incoming microphone samples into the ring buffer."""
        if status:
            self._callback_error_count += 1

        if status.input_overflow:
            self._overflow_count += 1

        self.buffer.push(indata[:, 0])

    def start(self) -> None:
        """Open and start the microphone input stream.

        Raises:
            RuntimeError: If the stream is already running.
        """
        with self._lock:
            if self._running:
                raise RuntimeError("Audio stream is already running.")

            self._stream = sd.InputStream(
                device=self.device.index,
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.block_size,
                callback=self._audio_callback,
            )

            try:
                self._stream.start()
            except Exception:
                self._stream.close()
                self._stream = None
                raise

            self._running = True

    def stop(self) -> None:
        """Stop and close the microphone input stream."""
        with self._lock:
            if self._stream is None:
                self._running = False
                return

            self._stream.stop()
            self._stream.close()
            self._stream = None
            self._running = False

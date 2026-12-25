"""Coordinate microphone capture, calibration, VAD, and speech segmentation."""
from __future__ import annotations

from collections import deque
from threading import Event, Lock, Thread
import time
from typing import Callable, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import AudioDevice
from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureConfig, FeatureExtractor
from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector
if TYPE_CHECKING:
    from caevris_voice.audio.stream import AudioStream
from caevris_voice.pipeline.config import PipelineConfig
from caevris_voice.pipeline.events import PipelineEvent, PipelineEventType, SpeechSegment
from caevris_voice.pipeline.state import PipelineState

EventCallback = Callable[[PipelineEvent], None]


def _create_audio_stream(config: AudioConfig, device: AudioDevice):
    """Import the hardware-dependent stream only when capture is started."""
    from caevris_voice.audio.stream import AudioStream
    return AudioStream(config, device)

class PipelineController:
    """Run the capture-to-VAD pipeline on a dedicated worker thread.

    The initial implementation intentionally stops at speech segmentation.
    Wake-word and STT backends are separate interfaces and are not invoked
    until their actual implementations are integrated.
    """

    def __init__(
        self,
        *,
        audio_config: AudioConfig,
        input_device: AudioDevice,
        pipeline_config: PipelineConfig | None = None,
        feature_config: FeatureConfig | None = None,
        detector: FeatureBasedActivityDetector | None = None,
        stream_factory: Callable[[AudioConfig, AudioDevice], AudioStream] = _create_audio_stream,
        on_event: EventCallback | None = None,
        on_frame_diagnostic: Callable[[object, int], None] | None = None,
        on_audio_chunk: Callable[[NDArray[np.float32], int], None] | None = None,
    ) -> None:
        """Create the controller and validate compatible audio settings."""
        audio_config.validate()
        self.config = pipeline_config or PipelineConfig()
        self.config.validate()
        self.audio_config = audio_config
        self.input_device = input_device
        self.feature_config = feature_config or FeatureConfig(
            sample_rate=audio_config.sample_rate,
            frame_length_ms=25.0,
            hop_length_ms=10.0,
            n_fft=512,
            n_mels=40,
            pad_end=False,
        )
        self.feature_config.validate()
        if self.feature_config.sample_rate != audio_config.sample_rate:
            raise ValueError("Feature and audio sample rates must match.")
        self.extractor = FeatureExtractor(self.feature_config)
        self.detector = detector or FeatureBasedActivityDetector(
            hop_length_ms=self.feature_config.hop_length_ms
        )
        self._stream_factory = stream_factory
        self._on_event = on_event
        self._on_frame_diagnostic = on_frame_diagnostic
        self._on_audio_chunk = on_audio_chunk
        self._stream: AudioStream | None = None
        self._state = PipelineState.STOPPED
        self._state_lock = Lock()
        self._stop_event = Event()
        self._worker: Thread | None = None
        self._error: Exception | None = None
        self._cursor = 0
        self._pending = np.empty(0, dtype=np.float32)
        self._calibration_audio = np.empty(0, dtype=np.float32)
        self._calibrated = False
        self._pre_roll: deque[NDArray[np.float32]] = deque()
        self._segment_frames: list[NDArray[np.float32]] = []
        self._segment_start_sample = 0
        self._processed_samples = 0
        self._pre_roll_frames = max(
            0, round(self.config.pre_roll_seconds * audio_config.sample_rate
                     / self.feature_config.hop_length_samples)
        )
        self._max_segment_frames = max(
            1, round(self.config.max_segment_seconds * audio_config.sample_rate
                     / self.feature_config.hop_length_samples)
        )

    @property
    def state(self) -> PipelineState:
        """Return the current pipeline state."""
        with self._state_lock:
            return self._state

    @property
    def error(self) -> Exception | None:
        """Return the last worker or stream exception."""
        return self._error

    @property
    def is_running(self) -> bool:
        """Return whether the worker thread is active."""
        return self._worker is not None and self._worker.is_alive()

    @property
    def captured_samples(self) -> int:
        """Return the absolute number of microphone samples captured so far."""
        stream = self._stream
        if stream is None:
            return self._processed_samples
        return int(stream.buffer.total_written)

    @property
    def processed_samples(self) -> int:
        """Return the absolute sample cursor consumed by the feature pipeline."""
        return int(self._processed_samples)

    def start(self) -> None:
        """Start microphone capture and the processing worker."""
        if self.state is not PipelineState.STOPPED:
            raise RuntimeError("Pipeline is already started.")
        self._stop_event.clear()
        self._error = None
        self._pending = np.empty(0, dtype=np.float32)
        self._calibration_audio = np.empty(0, dtype=np.float32)
        self._calibrated = False
        self._pre_roll.clear()
        self._segment_frames.clear()
        self.detector.reset()
        self._stream = self._stream_factory(self.audio_config, self.input_device)
        self._stream.start()
        self._cursor = self._stream.buffer.total_written
        self._processed_samples = self._cursor
        self._set_state(PipelineState.CALIBRATING)
        self._worker = Thread(
            target=self._run,
            name="caevris-audio-pipeline",
            daemon=True,
        )
        self._worker.start()

    def stop(self, timeout: float = 3.0) -> bool:
        """Request shutdown and wait up to ``timeout`` seconds."""
        self._stop_event.set()
        worker = self._worker
        if worker is not None:
            worker.join(timeout)
        if worker is not None and worker.is_alive():
            return False
        if self._stream is not None:
            self._stream.stop()
            self._stream = None
        self._set_state(PipelineState.STOPPED)
        return True

    def _set_state(self, state: PipelineState) -> None:
        """Update state and notify the optional event listener."""
        with self._state_lock:
            previous = self._state
            self._state = state
        if previous is not state:
            self._emit(PipelineEventType.STATE_CHANGED, {"previous": previous, "current": state})

    def _emit(self, event_type: PipelineEventType, payload: object | None = None) -> None:
        """Deliver one event while isolating callback failures from capture."""
        if self._on_event is None:
            return
        try:
            self._on_event(PipelineEvent(type=event_type, state=self.state, payload=payload))
        except Exception:
            # A UI/logging callback must not kill the real-time processing worker.
            return

    def _run(self) -> None:
        """Poll newly captured samples and process complete feature frames."""
        try:
            while not self._stop_event.is_set():
                assert self._stream is not None
                new_samples, next_cursor, dropped = self._stream.buffer.read_since(self._cursor)
                chunk_start = next_cursor - int(new_samples.size)
                self._cursor = next_cursor
                if new_samples.size:
                    self._emit_audio_chunk(new_samples, chunk_start)
                if dropped:
                    self._emit(PipelineEventType.BUFFER_OVERRUN, {"dropped_samples": dropped})
                    self._pending = np.empty(0, dtype=np.float32)
                    self._pre_roll.clear()
                    self._segment_frames.clear()
                    # Resume all sample positions from the absolute ring-buffer cursor.
                    self._processed_samples = chunk_start
                    self._calibration_audio = np.empty(0, dtype=np.float32)
                    self._calibrated = False
                    self.detector.reset()
                    self._set_state(PipelineState.CALIBRATING)
                if new_samples.size:
                    self._pending = np.concatenate((self._pending, new_samples))
                    self._process_pending()
                else:
                    self._stop_event.wait(self.config.poll_interval_seconds)
        except Exception as exc:
            self._error = exc
            self._set_state(PipelineState.ERROR)
            self._emit(PipelineEventType.ERROR, exc)
        finally:
            if self._stream is not None:
                try:
                    self._stream.stop()
                except Exception as exc:
                    self._error = self._error or exc

    def _process_pending(self) -> None:
        """Process complete frames while preserving overlap across input blocks."""
        frame_length = self.feature_config.frame_length_samples
        hop_length = self.feature_config.hop_length_samples
        if not self._calibrated:
            required = round(self.config.calibration_seconds * self.audio_config.sample_rate)
            take = min(required - self._calibration_audio.size, self._pending.size)
            if take > 0:
                self._calibration_audio = np.concatenate((
                    self._calibration_audio, self._pending[:take]
                ))
                self._pending = self._pending[take:]
            if self._calibration_audio.size < required:
                return
            calibration_features = compute_acoustic_features(
                self.extractor.extract(self._calibration_audio)
            )
            calibration = self.detector.calibrate(calibration_features)
            # Calibration audio is present in the WAV. Advance the absolute
            # cursor so the first diagnostic frame aligns with that WAV.
            self._processed_samples += required
            self._calibrated = True
            self._set_state(PipelineState.IDLE)
            self._emit(PipelineEventType.CALIBRATION_COMPLETED, calibration)
        if self._pending.size < frame_length:
            return
        feature_result = self.extractor.extract(self._pending)
        acoustic = compute_acoustic_features(feature_result)
        diagnostics = self.detector.process_with_diagnostics(acoustic)
        frames = feature_result.frames
        consumed = len(diagnostics)
        for index, diagnostic in enumerate(diagnostics):
            frame = np.asarray(frames[index], dtype=np.float32)
            frame_start = self._processed_samples + index * hop_length
            self._emit_frame_diagnostic(diagnostic, frame_start)
            self._handle_frame(frame, frame_start, diagnostic)
        consumed_samples = consumed * hop_length
        self._processed_samples += consumed_samples
        self._pending = self._pending[consumed_samples:]

    def _emit_frame_diagnostic(self, diagnostic: object, sample_index: int) -> None:
        """Deliver one frame diagnostic and its absolute audio sample index."""
        if self._on_frame_diagnostic is None:
            return
        try:
            self._on_frame_diagnostic(diagnostic, sample_index)
        except TypeError:
            # Preserve compatibility with existing one-argument callbacks.
            try:
                self._on_frame_diagnostic(diagnostic)
            except Exception:
                return
        except Exception:
            # Diagnostic consumers must not interrupt audio processing.
            return

    def _emit_audio_chunk(
        self, samples: NDArray[np.float32], sample_start: int
    ) -> None:
        """Deliver newly captured samples to an optional raw-audio recorder."""
        if self._on_audio_chunk is None:
            return
        try:
            self._on_audio_chunk(samples.copy(), sample_start)
        except Exception as exc:
            # Keep VAD alive, but make recording failures visible to the caller.
            self._error = self._error or exc
            self._emit(PipelineEventType.ERROR, {"audio_callback_error": repr(exc)})

    def _handle_frame(self, frame: NDArray[np.float32], frame_start: int, diagnostic: object) -> None:
        """Update rolling pre-roll and emit completed speech segments."""
        self._pre_roll.append(frame.copy())
        while len(self._pre_roll) > self._pre_roll_frames:
            self._pre_roll.popleft()
        if diagnostic.speech_started:
            self._set_state(PipelineState.LISTENING)
            self._segment_frames = [item.copy() for item in self._pre_roll]
            self._segment_start_sample = max(
                0, frame_start - max(0, len(self._segment_frames) - 1)
                * self.feature_config.hop_length_samples
            )
            self._emit(PipelineEventType.SPEECH_STARTED, {"sample": frame_start})
        elif diagnostic.speech_segment_active and self._segment_frames:
            self._segment_frames.append(frame.copy())
        if diagnostic.speech_ended and self._segment_frames:
            audio = self._join_frames(self._segment_frames)
            segment = SpeechSegment(
                audio=audio,
                sample_rate=self.audio_config.sample_rate,
                start_sample=self._segment_start_sample,
                end_sample=self._segment_start_sample + audio.size,
            )
            self._emit(PipelineEventType.SPEECH_ENDED, segment)
            self._segment_frames.clear()
            self._set_state(PipelineState.IDLE)
        elif len(self._segment_frames) > self._max_segment_frames:
            self._segment_frames.clear()
            self._set_state(PipelineState.IDLE)

    def _join_frames(self, frames: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Join overlapping analysis frames into one continuous waveform."""
        if not frames:
            return np.empty(0, dtype=np.float32)
        hop = self.feature_config.hop_length_samples
        output = np.empty(hop * (len(frames) - 1) + frames[-1].size, dtype=np.float32)
        output[:frames[0].size] = frames[0]
        for index, frame in enumerate(frames[1:], start=1):
            start = index * hop
            output[start:start + hop] = frame[:hop]
            output[start + hop:start + frame.size] = frame[hop:]
        return output

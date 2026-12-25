"""Unit tests for asynchronous CAEVRIS audio playback."""

from threading import Event
from time import sleep

import numpy as np
import pytest

from caevris_voice.audio.playback import (
    PlaybackEngine,
    PlaybackError,
    PlaybackState,
)
from caevris_voice.wakenet.tts import TTSResult


class FakeOutputBackend:
    """Capture backend calls and optionally block until cancellation."""

    def __init__(self, *, block: bool = False, fail: bool = False) -> None:
        """Configure the fake backend behavior."""
        self.block = block
        self.fail = fail
        self.started = Event()
        self.received: dict | None = None

    def play(self, audio, sample_rate, device, volume, stop_event) -> None:
        """Record arguments and optionally wait for a stop request."""
        self.received = {
            "audio": audio.copy(),
            "sample_rate": sample_rate,
            "device": device,
            "volume": volume,
        }
        self.started.set()
        if self.fail:
            raise RuntimeError("simulated output failure")
        if self.block:
            stop_event.wait(timeout=2.0)


def make_result(audio: np.ndarray | None = None) -> TTSResult:
    """Build a minimal valid TTSResult for playback tests."""
    samples = np.zeros(1600, dtype=np.float32) if audio is None else audio
    return TTSResult(
        audio=samples,
        sample_rate=16_000,
        provider_name="test",
        model_name="test-model",
        model_version="1",
        voice_id="test-voice",
        language="de",
        text="Hallo",
        synthesis_text="Hallo",
    )


def test_playback_runs_asynchronously_and_returns_to_idle() -> None:
    """Verify that a short fake playback completes without blocking play()."""
    backend = FakeOutputBackend()
    engine = PlaybackEngine(backend=backend)

    engine.play(make_result())

    assert backend.started.wait(1.0)
    assert engine.wait(timeout=1.0)
    assert engine.state is PlaybackState.IDLE
    assert backend.received["sample_rate"] == 16_000


def test_playback_passes_device_and_volume_to_backend() -> None:
    """Verify configured output device and volume are forwarded."""
    backend = FakeOutputBackend()
    engine = PlaybackEngine(backend=backend, device=3, volume=0.4)

    engine.play(make_result())
    assert engine.wait(timeout=1.0)

    assert backend.received["device"] == 3
    assert backend.received["volume"] == pytest.approx(0.4)


def test_stop_cancels_active_playback() -> None:
    """Verify stop signals the backend and waits for worker completion."""
    backend = FakeOutputBackend(block=True)
    engine = PlaybackEngine(backend=backend)

    engine.play(make_result())
    assert backend.started.wait(1.0)

    assert engine.stop(wait=True, timeout=1.0)
    assert engine.state is PlaybackState.IDLE


def test_play_rejects_a_second_concurrent_request() -> None:
    """Prevent overlapping playback on one engine instance."""
    backend = FakeOutputBackend(block=True)
    engine = PlaybackEngine(backend=backend)

    engine.play(make_result())
    assert backend.started.wait(1.0)

    with pytest.raises(PlaybackError, match="already active"):
        engine.play(make_result())

    engine.stop()


def test_backend_errors_are_exposed() -> None:
    """Preserve backend failures for the caller to inspect."""
    engine = PlaybackEngine(backend=FakeOutputBackend(fail=True))

    engine.play(make_result())
    assert engine.wait(timeout=1.0)

    assert isinstance(engine.last_error, RuntimeError)
    assert engine.state is PlaybackState.IDLE


def test_close_prevents_future_playback() -> None:
    """Verify close is terminal for the engine instance."""
    engine = PlaybackEngine(backend=FakeOutputBackend())

    assert engine.close()
    assert engine.state is PlaybackState.CLOSED

    with pytest.raises(PlaybackError, match="closed"):
        engine.play(make_result())


def test_volume_validation() -> None:
    """Reject invalid volume values both during construction and updates."""
    with pytest.raises(ValueError):
        PlaybackEngine(volume=1.5)

    engine = PlaybackEngine(backend=FakeOutputBackend())
    with pytest.raises(ValueError):
        engine.volume = -0.1


def test_play_rejects_non_finite_audio() -> None:
    """Reject invalid samples before starting the background worker."""
    engine = PlaybackEngine(backend=FakeOutputBackend())
    audio = np.zeros(100, dtype=np.float32)
    audio[0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        engine.play(make_result(audio))

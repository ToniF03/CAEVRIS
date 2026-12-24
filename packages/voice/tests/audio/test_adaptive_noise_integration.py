"""Integration tests for adaptive VAD noise tracking."""

import numpy as np
import pytest

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMonitor


SAMPLE_RATE = 16000
BLOCK_SIZE = 320


def make_block(dbfs: float) -> np.ndarray:
    """Create a constant-amplitude test block at the requested dBFS level."""
    amplitude = 10.0 ** (dbfs / 20.0)
    return np.full(BLOCK_SIZE, amplitude, dtype=np.float32)


def test_adaptive_vad_uses_robust_upward_noise_tracking():
    """Verify that a sub-threshold loud block barely raises the noise floor."""
    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=1.0,
        noise_alpha=0.05,
        noise_alpha_up=0.001,
        noise_max_rise_db=12.0,
    )
    monitor = AudioMonitor()

    # Calibrate with 1 second of quiet background audio.
    quiet_metrics = monitor.analyze(make_block(-90.0))
    for _ in range(50):
        detector.process(quiet_metrics)

    assert detector.is_calibrated
    initial_floor = detector.noise_floor_dbfs
    assert initial_floor == pytest.approx(-90.0, abs=0.1)

    # This block is below the -50 dBFS start threshold and must not
    # substantially contaminate the estimated background level.
    louder_metrics = monitor.analyze(make_block(-56.0))
    detector.process(louder_metrics)

    assert detector.noise_floor_dbfs > initial_floor
    assert detector.noise_floor_dbfs - initial_floor < 0.1


def test_adaptive_vad_does_not_update_noise_floor_during_speech_candidate():
    """Verify that a STARTING speech candidate is excluded from noise updates."""
    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=0.02,
        noise_alpha=0.05,
        noise_alpha_up=0.001,
    )
    monitor = AudioMonitor()

    detector.process(monitor.analyze(make_block(-80.0)))
    initial_floor = detector.noise_floor_dbfs

    # A strong block should create a speech candidate or active state.
    result = detector.process(monitor.analyze(make_block(-25.0)))

    assert result.state != ActivityState.IDLE
    assert detector.noise_floor_dbfs == pytest.approx(initial_floor)

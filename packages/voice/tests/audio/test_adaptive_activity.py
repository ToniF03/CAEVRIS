
"""Tests for adaptive voice activity detection."""

import pytest

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMetrics


def create_metrics(dbfs: float, sample_count: int = 1600) -> AudioMetrics:
    """Create test metrics representing an audio block."""
    return AudioMetrics(
        rms=0.1,
        peak=0.1,
        dbfs=dbfs,
        clipping_samples=0,
        clipping_ratio=0.0,
        is_silent=False,
        sample_count=sample_count,
    )


def calibrate_detector(
    detector: AdaptiveAudioActivityDetector,
    dbfs: float = -60.0,
) -> None:
    """Complete initial calibration using a stable background level."""
    for _ in range(10):
        detector.process(create_metrics(dbfs))


def test_initial_state():
    """Verify that the detector starts without calibration."""
    detector = AdaptiveAudioActivityDetector()

    assert detector.is_calibrated is False
    assert detector.noise_floor_dbfs is None
    assert detector.calibration_progress == 0.0


def test_calibration_progress():
    """Verify that calibration progress reflects processed samples."""
    detector = AdaptiveAudioActivityDetector()

    detector.process(create_metrics(-60.0))

    assert detector.calibration_progress == pytest.approx(0.1)
    assert detector.is_calibrated is False


def test_calibration_initializes_noise_floor():
    """Verify that calibration initializes the noise floor."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector, -60.0)

    assert detector.is_calibrated is True
    assert detector.noise_floor_dbfs == pytest.approx(-60.0)


def test_calibration_uses_median():
    """Verify that a single loud measurement does not dominate calibration."""
    detector = AdaptiveAudioActivityDetector(
        sample_rate=16000,
        calibration_duration=0.3,
    )

    detector.process(create_metrics(-60.0))
    detector.process(create_metrics(-60.0))
    detector.process(create_metrics(-20.0))

    assert detector.is_calibrated is True
    assert detector.noise_floor_dbfs == pytest.approx(-60.0)


def test_dynamic_thresholds():
    """Verify that thresholds are calculated relative to the noise floor."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector, -60.0)

    assert detector.start_threshold_dbfs == pytest.approx(-48.0)
    assert detector.stop_threshold_dbfs == pytest.approx(-54.0)


def test_speech_detection_after_calibration():
    """Verify that speech can be detected after initial calibration."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector, -60.0)

    first = detector.process(create_metrics(-40.0))
    second = detector.process(create_metrics(-40.0))

    assert first.state == ActivityState.STARTING
    assert second.state == ActivityState.ACTIVE
    assert second.speech_started is True


def test_noise_floor_is_frozen_during_speech():
    """Verify that the noise estimate does not change during speech."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector, -60.0)

    detector.process(create_metrics(-40.0))
    detector.process(create_metrics(-40.0))

    initial_floor = detector.noise_floor_dbfs

    detector.process(create_metrics(-25.0))
    detector.process(create_metrics(-25.0))

    assert detector.noise_floor_dbfs == pytest.approx(initial_floor)


def test_noise_floor_updates_during_idle():
    """Verify that the background estimate adapts while idle."""
    detector = AdaptiveAudioActivityDetector(noise_alpha=0.5)

    calibrate_detector(detector, -60.0)

    initial_floor = detector.noise_floor_dbfs

    detector.process(create_metrics(-55.0))

    assert detector.noise_floor_dbfs > initial_floor


def test_thresholds_are_bounded():
    """Verify that adaptive thresholds remain within configured limits."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector, -90.0)

    assert detector.start_threshold_dbfs == pytest.approx(-50.0)
    assert detector.stop_threshold_dbfs == pytest.approx(-60.0)

    loud_detector = AdaptiveAudioActivityDetector()
    calibrate_detector(loud_detector, -20.0)

    assert loud_detector.start_threshold_dbfs == pytest.approx(-25.0)
    assert loud_detector.stop_threshold_dbfs == pytest.approx(-28.0)


def test_reset():
    """Verify that reset clears all adaptive detection state."""
    detector = AdaptiveAudioActivityDetector()

    calibrate_detector(detector)
    detector.reset()

    assert detector.is_calibrated is False
    assert detector.noise_floor_dbfs is None
    assert detector.calibration_progress == 0.0
    assert detector.detector.state == ActivityState.IDLE


def test_invalid_configuration():
    """Verify that invalid adaptive VAD configuration is rejected."""
    with pytest.raises(ValueError):
        AdaptiveAudioActivityDetector(sample_rate=0)

    with pytest.raises(ValueError):
        AdaptiveAudioActivityDetector(calibration_duration=0)

    with pytest.raises(ValueError):
        AdaptiveAudioActivityDetector(
            start_margin_db=5.0,
            stop_margin_db=6.0,
        )

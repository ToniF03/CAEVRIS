"""Tests for the feature-based CAEVRIS activity detector."""

import numpy as np
import pytest

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.features.acoustic import AcousticFeatureResult
from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector


def make_features(
    rms: list[float],
    zcr: list[float],
    *,
    centroid: float = 1000.0,
    flatness: float = 0.1,
) -> AcousticFeatureResult:
    """Create aligned acoustic feature arrays for detector tests."""
    count = len(rms)
    return AcousticFeatureResult(
        rms=np.asarray(rms, dtype=np.float64),
        zero_crossing_rate=np.asarray(zcr, dtype=np.float64),
        spectral_centroid=np.full(count, centroid),
        spectral_flatness=np.full(count, flatness),
        spectral_flux=np.zeros(count),
    )


def make_detector() -> FeatureBasedActivityDetector:
    """Return a detector calibrated against a quiet synthetic noise floor."""
    detector = FeatureBasedActivityDetector(
        hop_length_ms=10,
        min_speech_duration=0.05,
        min_silence_duration=0.05,
    )
    noise = make_features([1e-5] * 100, [0.03] * 100)
    detector.calibrate(noise)
    return detector


def test_detector_requires_calibration():
    """Reject processing until a noise-only calibration has been supplied."""
    detector = FeatureBasedActivityDetector()
    with pytest.raises(RuntimeError):
        detector.process(make_features([0.1], [0.2]))


def test_normal_speech_is_detected_by_energy_path():
    """Confirm sustained loud speech after the configured onset duration."""
    detector = make_detector()
    results = detector.process(make_features([0.02] * 10, [0.07] * 10))

    assert any(result.speech_started for result in results)
    assert results[-1].state == ActivityState.ACTIVE


def test_quiet_high_zcr_speech_uses_whisper_path():
    """Detect quiet noise-like speech above the calibrated whisper threshold."""
    detector = make_detector()
    results = detector.process(make_features([0.0002] * 10, [0.30] * 10))

    assert any(result.speech_started for result in results)
    assert results[-1].state == ActivityState.ACTIVE


def test_quiet_low_zcr_background_does_not_trigger_whisper_path():
    """Reject quiet background frames without the elevated ZCR signature."""
    detector = make_detector()
    results = detector.process(make_features([3e-5] * 20, [0.04] * 20))

    assert not any(result.speech_started for result in results)
    assert results[-1].state == ActivityState.IDLE


def test_single_loud_frame_does_not_confirm_speech():
    """Reject an isolated impulse shorter than the minimum speech duration."""
    detector = make_detector()
    results = detector.process(
        make_features([0.02] + [1e-5] * 20, [0.2] + [0.03] * 20)
    )

    assert not any(result.speech_started for result in results)
    assert results[-1].state == ActivityState.IDLE


def test_speech_ends_after_configured_silence():
    """Emit one end event after sustained non-candidate frames."""
    detector = make_detector()
    speech = detector.process(make_features([0.02] * 10, [0.07] * 10))
    silence = detector.process(make_features([1e-5] * 10, [0.03] * 10))

    assert any(result.speech_started for result in speech)
    assert sum(result.speech_ended for result in silence) == 1
    assert silence[-1].state == ActivityState.IDLE


def test_reset_retains_calibration():
    """Reset temporal state without requiring a second noise calibration."""
    detector = make_detector()
    detector.process(make_features([0.02] * 10, [0.07] * 10))
    detector.reset()

    assert detector.is_calibrated
    assert detector.state == ActivityState.IDLE


def test_mismatched_feature_lengths_are_rejected():
    """Reject feature arrays that do not describe the same frames."""
    detector = make_detector()
    features = make_features([0.1, 0.1], [0.1])
    with pytest.raises(ValueError):
        detector.process(features)


def test_whisper_path_rejects_implausible_spectral_centroid():
    """Reject the quiet onset path for extremely low-centroid tonal noise."""
    detector = make_detector()
    calibration = detector.calibration
    assert calibration is not None
    level = 10 ** ((calibration.whisper_threshold_dbfs + calibration.start_threshold_dbfs) / 2 / 20)
    diagnostics = detector.process_with_diagnostics(
        make_features([level] * 10, [0.30] * 10, centroid=100.0)
    )
    assert not any(item.whisper_candidate for item in diagnostics)
    assert not any(item.speech_started for item in diagnostics)


def test_whisper_path_rejects_high_spectral_flatness():
    """Reject broadband-like quiet noise from the whisper onset path."""
    detector = make_detector()
    calibration = detector.calibration
    assert calibration is not None
    level = 10 ** ((calibration.whisper_threshold_dbfs + calibration.start_threshold_dbfs) / 2 / 20)
    diagnostics = detector.process_with_diagnostics(
        make_features([level] * 10, [0.30] * 10, flatness=0.8)
    )
    assert not any(item.whisper_candidate for item in diagnostics)
    assert not any(item.speech_started for item in diagnostics)

"""Tests for the feature-based VAD state machine and release hysteresis."""

from types import SimpleNamespace

import numpy as np
import pytest

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector


def make_features(rms: list[float], zcr: list[float]) -> SimpleNamespace:
    """Build a minimal acoustic-feature object for deterministic VAD tests."""
    count = len(rms)
    return SimpleNamespace(
        rms=np.asarray(rms, dtype=np.float64),
        zero_crossing_rate=np.asarray(zcr, dtype=np.float64),
        spectral_centroid=np.full(count, 1000.0, dtype=np.float64),
        spectral_flatness=np.full(count, 0.1, dtype=np.float64),
        spectral_flux=np.zeros(count, dtype=np.float64),
    )


def calibrated_detector() -> FeatureBasedActivityDetector:
    """Create a detector calibrated against a stable synthetic noise floor."""
    detector = FeatureBasedActivityDetector(
        hop_length_ms=10.0,
        min_speech_duration=0.03,
        min_silence_duration=0.05,
    )
    detector.calibrate(make_features([1e-5] * 100, [0.03] * 100))
    return detector


def test_starting_requires_consecutive_start_candidates() -> None:
    """Reject a short event that does not reach the minimum speech duration."""
    detector = calibrated_detector()
    results = detector.process(make_features([0.01, 1e-5, 0.01], [0.2, 0.03, 0.2]))
    assert all(not result.speech_started for result in results)
    assert detector.state == ActivityState.STARTING


def test_release_threshold_holds_speech_below_start_threshold() -> None:
    """Keep speech active when energy dips below onset but remains above release."""
    detector = calibrated_detector()
    calibration = detector.calibration
    assert calibration is not None

    start_level = 10 ** ((calibration.start_threshold_dbfs + 3.0) / 20.0)
    hold_level = 10 ** ((calibration.stop_threshold_dbfs + 1.0) / 20.0)
    noise_level = 1e-5

    rms = [start_level] * 5 + [hold_level] * 20
    results = detector.process(make_features(rms, [0.03] * len(rms)))

    assert any(result.speech_started for result in results)
    assert all(result.state == ActivityState.ACTIVE for result in results[4:])
    assert not any(result.speech_ended for result in results)


def test_speech_ends_after_sustained_level_below_release_threshold() -> None:
    """End speech only after the configured release interval has elapsed."""
    detector = calibrated_detector()
    calibration = detector.calibration
    assert calibration is not None

    start_level = 10 ** ((calibration.start_threshold_dbfs + 3.0) / 20.0)
    rms = [start_level] * 5 + [1e-5] * 8
    results = detector.process(make_features(rms, [0.03] * len(rms)))

    assert sum(result.speech_ended for result in results) == 1
    assert results[-1].state == ActivityState.IDLE


def test_whisper_candidate_can_start_below_normal_energy_threshold() -> None:
    """Exercise the high-ZCR onset path without triggering normal energy."""
    detector = calibrated_detector()
    calibration = detector.calibration
    assert calibration is not None

    level = 10 ** ((calibration.whisper_threshold_dbfs + calibration.start_threshold_dbfs) / 2 / 20)
    features = make_features([level] * 5, [0.30] * 5)
    diagnostics = detector.process_with_diagnostics(features)

    assert all(not item.energy_candidate for item in diagnostics)
    assert all(item.whisper_candidate for item in diagnostics)
    assert any(item.speech_started for item in diagnostics)


def test_low_zcr_at_same_level_does_not_start_speech() -> None:
    """Reject a quiet frame sequence when its ZCR does not exceed calibration."""
    detector = calibrated_detector()
    calibration = detector.calibration
    assert calibration is not None

    level = 10 ** ((calibration.whisper_threshold_dbfs + calibration.start_threshold_dbfs) / 2 / 20)
    diagnostics = detector.process_with_diagnostics(
        make_features([level] * 10, [0.04] * 10)
    )

    assert not any(item.candidate for item in diagnostics)
    assert detector.state == ActivityState.IDLE


def test_diagnostics_distinguish_start_and_hold_candidates() -> None:
    """Expose the lower hold threshold independently from the start decision."""
    detector = calibrated_detector()
    calibration = detector.calibration
    assert calibration is not None

    level = 10 ** ((calibration.stop_threshold_dbfs + calibration.start_threshold_dbfs) / 2 / 20)
    diagnostics = detector.process_with_diagnostics(
        make_features([level], [0.03])
    )

    assert diagnostics[0].candidate is False
    assert diagnostics[0].hold_candidate is True


def test_process_api_remains_compatible() -> None:
    """Keep the original process method returning ActivityResult instances."""
    detector = calibrated_detector()
    results = detector.process(make_features([0.01] * 5, [0.03] * 5))
    assert len(results) == 5
    assert all(hasattr(result, "speech_started") for result in results)


def test_calibration_is_required() -> None:
    """Reject processing until a noise-only calibration has been supplied."""
    detector = FeatureBasedActivityDetector()
    with pytest.raises(RuntimeError):
        detector.process(make_features([0.01], [0.2]))

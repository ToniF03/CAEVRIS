"""Tests for separated frame-level speech and segment-level endpointing."""

from types import SimpleNamespace

import numpy as np

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.feature_activity import (
    FeatureBasedActivityDetector,
    FeatureVADCalibration,
)


def make_features(rms_dbfs: list[float]) -> SimpleNamespace:
    """Build matching synthetic acoustic feature arrays from RMS dBFS values."""
    rms = np.power(10.0, np.asarray(rms_dbfs, dtype=np.float64) / 20.0)
    count = rms.size
    return SimpleNamespace(
        rms=rms,
        zero_crossing_rate=np.full(count, 0.10),
        spectral_centroid=np.full(count, 1000.0),
        spectral_flatness=np.full(count, 0.1),
        spectral_flux=np.zeros(count),
    )


def make_detector() -> FeatureBasedActivityDetector:
    """Create a calibrated detector with short timings for deterministic tests."""
    detector = FeatureBasedActivityDetector(
        hop_length_ms=10.0,
        min_speech_duration=0.02,
        min_silence_duration=0.03,
    )
    detector.calibration = FeatureVADCalibration(
        noise_floor_dbfs=-90.0,
        noise_zcr_p95=0.02,
        start_threshold_dbfs=-50.0,
        stop_threshold_dbfs=-60.0,
        whisper_threshold_dbfs=-55.0,
    )
    return detector


def test_frame_speech_turns_off_immediately_during_endpointing() -> None:
    """A silent frame is not frame-level speech during the segment hangover."""
    detector = make_detector()
    results = detector.process_with_diagnostics(
        make_features([-40.0, -40.0, -100.0, -100.0, -100.0])
    )

    assert results[1].speech_started is True
    assert results[2].state == ActivityState.STOPPING
    assert results[2].speech_candidate is False
    assert results[2].speech_active is False
    assert results[2].speech_segment_active is True
    assert results[2].speech_endpointing is True
    assert results[2].is_speech is True
    assert results[4].state == ActivityState.IDLE
    assert results[4].speech_segment_active is False
    assert results[4].speech_ended is True


def test_speech_activity_is_true_for_confirmed_speech_frames() -> None:
    """Confirmed frames expose frame activity separately from segment activity."""
    detector = make_detector()
    results = detector.process_with_diagnostics(make_features([-40.0, -40.0, -40.0]))

    assert results[1].state == ActivityState.ACTIVE
    assert results[1].speech_candidate is True
    assert results[1].speech_active is True
    assert results[1].speech_segment_active is True
    assert results[1].speech_endpointing is False


def test_legacy_process_keeps_segment_level_is_speech_semantics() -> None:
    """The legacy ActivityResult flag remains active through endpointing."""
    detector = make_detector()
    results = detector.process(make_features([-40.0, -40.0, -100.0]))

    assert results[2].state == ActivityState.STOPPING
    assert results[2].is_speech is True


"""Tests for CAEVRIS noise calibration."""

import json

import numpy as np
import pytest

from caevris_voice.audio.calibration import (
    calibrate_noise_floor,
    load_calibration,
    save_calibration,
)


def test_calibration_returns_expected_frame_count():
    """Verify that audio is divided into the expected number of blocks."""
    audio = np.zeros(16000, dtype=np.float32)

    result = calibrate_noise_floor(audio)

    assert result.frame_count == 50
    assert result.frame_length == 320
    assert result.calibration_duration_seconds == 1.0


def test_calibration_handles_incomplete_final_frame():
    """Verify that the final incomplete block is padded."""
    audio = np.zeros(500, dtype=np.float32)

    result = calibrate_noise_floor(audio)

    assert result.frame_count == 2


def test_calibration_percentiles_are_ordered():
    """Verify that noise-level percentiles are monotonically increasing."""
    rng = np.random.default_rng(42)
    audio = rng.normal(0.0, 0.001, 16000)

    result = calibrate_noise_floor(audio)

    assert (
        result.lower_percentile_dbfs
        <= result.median_dbfs
        <= result.upper_percentile_dbfs
    )


def test_calibration_detects_increased_background_level():
    """Verify that stronger background noise produces a higher measured level."""
    quiet = np.random.default_rng(1).normal(0.0, 0.0001, 16000)
    loud = np.random.default_rng(1).normal(0.0, 0.01, 16000)

    quiet_result = calibrate_noise_floor(quiet)
    loud_result = calibrate_noise_floor(loud)

    assert loud_result.median_dbfs > quiet_result.median_dbfs


def test_calibration_metadata_roundtrip(tmp_path):
    """Verify that calibration metadata can be saved and loaded."""
    audio = np.random.default_rng(42).normal(0.0, 0.001, 16000)
    calibration = calibrate_noise_floor(audio)

    output_path = tmp_path / "calibration.json"

    save_calibration(calibration, output_path)
    loaded = load_calibration(output_path)

    assert loaded == calibration


def test_calibration_json_is_readable(tmp_path):
    """Verify that saved calibration metadata is valid JSON."""
    audio = np.zeros(16000)
    calibration = calibrate_noise_floor(audio)

    output_path = tmp_path / "calibration.json"
    save_calibration(calibration, output_path)

    data = json.loads(output_path.read_text(encoding="utf-8"))

    assert data["sample_rate"] == 16000
    assert data["frame_length"] == 320


@pytest.mark.parametrize(
    "audio",
    [
        np.array([]),
        np.zeros((100, 2)),
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
    ],
)
def test_calibration_rejects_invalid_audio(audio):
    """Reject empty, multichannel, or non-finite calibration audio."""
    with pytest.raises(ValueError):
        calibrate_noise_floor(audio)


@pytest.mark.parametrize(
    "sample_rate, frame_length",
    [
        (0, 320),
        (16000, 0),
        (True, 320),
        (16000, True),
    ],
)
def test_calibration_rejects_invalid_parameters(sample_rate, frame_length):
    """Reject invalid sampling rates and frame lengths."""
    with pytest.raises(ValueError):
        calibrate_noise_floor(
            np.zeros(16000),
            sample_rate=sample_rate,
            frame_length=frame_length,
        )


def test_load_calibration_rejects_inconsistent_percentiles(tmp_path):
    """Reject calibration files whose percentile ordering is invalid."""
    data = {
        "sample_rate": 16000,
        "frame_length": 320,
        "frame_count": 50,
        "lower_percentile_dbfs": -40.0,
        "median_dbfs": -50.0,
        "upper_percentile_dbfs": -30.0,
        "calibration_duration_seconds": 1.0,
    }

    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_calibration(path)

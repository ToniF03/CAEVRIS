
"""Tests for adaptive noise floor estimation."""

import math

import pytest

from caevris_voice.audio.noise_floor import NoiseFloorEstimator


def test_initialization():
    """Verify that the estimator starts without an estimate."""
    estimator = NoiseFloorEstimator()

    assert estimator.is_initialized is False
    assert estimator.noise_floor_dbfs is None


def test_first_measurement_initializes_estimator():
    """Verify that the first eligible measurement initializes the estimate."""
    estimator = NoiseFloorEstimator()

    result = estimator.update(-50.0)

    assert result.initialized is True
    assert result.updated is True
    assert result.noise_floor_dbfs == pytest.approx(-50.0)


def test_ewma_update():
    """Verify that new measurements gradually change the noise estimate."""
    estimator = NoiseFloorEstimator(alpha=0.1)

    estimator.update(-50.0)
    result = estimator.update(-40.0)

    expected_power = (
        0.1 * 10.0 ** (-40.0 / 10.0)
        + 0.9 * 10.0 ** (-50.0 / 10.0)
    )
    expected_dbfs = 10.0 * math.log10(expected_power)

    assert result.noise_floor_dbfs == pytest.approx(expected_dbfs)


def test_speech_freezes_estimator():
    """Verify that speech measurements do not affect the noise estimate."""
    estimator = NoiseFloorEstimator(alpha=0.5)

    estimator.update(-50.0)
    result = estimator.update(-20.0, speech_active=True)

    assert result.updated is False
    assert result.noise_floor_dbfs == pytest.approx(-50.0)


def test_speech_does_not_initialize_estimator():
    """Verify that speech cannot initialize the noise estimate."""
    estimator = NoiseFloorEstimator()

    result = estimator.update(-20.0, speech_active=True)

    assert result.initialized is False
    assert result.noise_floor_dbfs is None


def test_silence_measurement():
    """Verify that digital silence is handled correctly."""
    estimator = NoiseFloorEstimator()

    result = estimator.update(float("-inf"))

    assert result.noise_floor_dbfs == float("-inf")


def test_initial_noise_floor():
    """Verify that an initial estimate can be provided."""
    estimator = NoiseFloorEstimator(
        initial_noise_floor_dbfs=-55.0
    )

    assert estimator.is_initialized is True
    assert estimator.noise_floor_dbfs == pytest.approx(-55.0)


def test_reset():
    """Verify that reset clears the current estimate."""
    estimator = NoiseFloorEstimator()

    estimator.update(-50.0)
    estimator.reset()

    assert estimator.is_initialized is False
    assert estimator.noise_floor_dbfs is None


def test_invalid_alpha():
    """Verify that alpha must be between zero and one."""
    with pytest.raises(ValueError):
        NoiseFloorEstimator(alpha=0.0)

    with pytest.raises(ValueError):
        NoiseFloorEstimator(alpha=1.5)


def test_invalid_measurement():
    """Verify that invalid dBFS measurements are rejected."""
    estimator = NoiseFloorEstimator()

    with pytest.raises(ValueError):
        estimator.update(float("nan"))

    with pytest.raises(ValueError):
        estimator.update(1.0)


def test_alpha_one_uses_latest_measurement():
    """Verify that alpha one completely replaces the previous estimate."""
    estimator = NoiseFloorEstimator(alpha=1.0)

    estimator.update(-50.0)
    result = estimator.update(-35.0)

    assert result.noise_floor_dbfs == pytest.approx(-35.0)

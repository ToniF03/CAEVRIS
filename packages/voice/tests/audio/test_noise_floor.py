"""Tests for robust adaptive noise floor estimation."""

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


def test_downward_ewma_uses_alpha():
    """Verify that quieter measurements use the configured fast alpha."""
    estimator = NoiseFloorEstimator(alpha=0.1, alpha_up=0.01)
    estimator.update(-40.0)
    result = estimator.update(-50.0)

    expected_power = (
        0.1 * 10.0 ** (-50.0 / 10.0)
        + 0.9 * 10.0 ** (-40.0 / 10.0)
    )
    expected_dbfs = 10.0 * math.log10(expected_power)

    assert result.noise_floor_dbfs == pytest.approx(expected_dbfs)


def test_upward_measurement_uses_slower_alpha():
    """Verify that louder measurements use alpha_up rather than alpha."""
    estimator = NoiseFloorEstimator(alpha=0.5, alpha_up=0.01)
    estimator.update(-50.0)
    result = estimator.update(-40.0)

    expected_power = (
        0.01 * 10.0 ** (-40.0 / 10.0)
        + 0.99 * 10.0 ** (-50.0 / 10.0)
    )
    expected_dbfs = 10.0 * math.log10(expected_power)

    assert result.noise_floor_dbfs == pytest.approx(expected_dbfs)


def test_large_upward_outlier_is_limited():
    """Verify that a loud isolated block cannot sharply raise the estimate."""
    estimator = NoiseFloorEstimator(
        alpha=0.1,
        alpha_up=0.1,
        max_rise_db=8.0,
        initial_noise_floor_dbfs=-80.0,
    )

    result = estimator.update(-20.0)

    limited_power = 10.0 ** (-72.0 / 10.0)
    expected_power = (
        0.1 * limited_power
        + 0.9 * 10.0 ** (-80.0 / 10.0)
    )
    expected_dbfs = 10.0 * math.log10(expected_power)

    assert result.noise_floor_dbfs == pytest.approx(expected_dbfs)
    assert result.noise_floor_dbfs < -72.0


def test_repeated_louder_background_is_followed_slowly():
    """Verify that sustained higher ambient energy is eventually tracked."""
    estimator = NoiseFloorEstimator(
        alpha=0.1,
        alpha_up=0.01,
        max_rise_db=8.0,
        initial_noise_floor_dbfs=-70.0,
    )

    initial = estimator.noise_floor_dbfs
    for _ in range(500):
        estimator.update(-60.0)

    assert estimator.noise_floor_dbfs > initial
    assert estimator.noise_floor_dbfs < -60.0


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


def test_finite_measurement_recovers_from_digital_silence():
    """Verify that a finite measurement can replace a zero-power estimate."""
    estimator = NoiseFloorEstimator()
    estimator.update(float("-inf"))

    result = estimator.update(-60.0)

    assert result.noise_floor_dbfs == pytest.approx(-60.0)


def test_initial_noise_floor():
    """Verify that an initial estimate can be provided."""
    estimator = NoiseFloorEstimator(initial_noise_floor_dbfs=-55.0)

    assert estimator.is_initialized is True
    assert estimator.noise_floor_dbfs == pytest.approx(-55.0)


def test_reset():
    """Verify that reset clears the current estimate."""
    estimator = NoiseFloorEstimator()
    estimator.update(-50.0)
    estimator.reset()

    assert estimator.is_initialized is False
    assert estimator.noise_floor_dbfs is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"alpha": float("nan")},
        {"alpha_up": 0.0},
        {"alpha_up": 1.5},
        {"alpha_up": float("inf")},
        {"max_rise_db": 0.0},
        {"max_rise_db": -1.0},
        {"max_rise_db": float("nan")},
    ],
)
def test_invalid_configuration(kwargs):
    """Verify that invalid estimator configuration is rejected."""
    with pytest.raises(ValueError):
        NoiseFloorEstimator(**kwargs)


def test_invalid_initial_noise_floor():
    """Verify that invalid initial noise floor values are rejected."""
    with pytest.raises(ValueError):
        NoiseFloorEstimator(initial_noise_floor_dbfs=1.0)
    with pytest.raises(ValueError):
        NoiseFloorEstimator(initial_noise_floor_dbfs=float("-inf"))


def test_invalid_measurement():
    """Verify that invalid dBFS measurements are rejected."""
    estimator = NoiseFloorEstimator()

    with pytest.raises(ValueError):
        estimator.update(float("nan"))
    with pytest.raises(ValueError):
        estimator.update(1.0)
    with pytest.raises(ValueError):
        estimator.update(float("inf"))


def test_alpha_one_uses_latest_quieter_measurement():
    """Verify that alpha one fully adopts a downward measurement."""
    estimator = NoiseFloorEstimator(alpha=1.0, initial_noise_floor_dbfs=-40.0)

    result = estimator.update(-50.0)

    assert result.noise_floor_dbfs == pytest.approx(-50.0)

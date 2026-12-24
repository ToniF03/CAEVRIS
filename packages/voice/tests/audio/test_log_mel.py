
"""Tests for logarithmic Mel spectrogram computation."""

import numpy as np
import pytest

from caevris_voice.audio.features.log_mel import compute_log_mel


def test_log_mel_known_values():
    """Verify logarithmic conversion for known Mel energies."""
    energies = np.array([1.0, 0.1, 0.01, 0.001])

    result = compute_log_mel(energies)

    expected = np.array([0.0, -1.0, -2.0, -3.0])

    np.testing.assert_allclose(result, expected)


def test_log_mel_preserves_shape():
    """Verify that the input shape is preserved."""
    energies = np.ones((98, 40))

    result = compute_log_mel(energies)

    assert result.shape == (98, 40)


def test_log_mel_returns_float64():
    """Verify that the output uses float64 precision."""
    energies = np.ones((10, 40), dtype=np.float32)

    result = compute_log_mel(energies)

    assert result.dtype == np.float64


def test_log_mel_handles_zeros():
    """Verify that zero energies are safely handled by the numerical floor."""
    energies = np.zeros(40)

    result = compute_log_mel(energies)

    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, np.log10(1e-10))


def test_log_mel_applies_custom_floor():
    """Verify that energies below a custom floor are clamped."""
    energies = np.array([0.0, 0.001, 1.0])

    result = compute_log_mel(energies, amin=1e-3)

    expected = np.array([-3.0, -3.0, 0.0])

    np.testing.assert_allclose(result, expected)


def test_log_mel_is_monotonic():
    """Verify that larger energies produce larger log-Mel values."""
    energies = np.array([0.001, 0.01, 0.1, 1.0])

    result = compute_log_mel(energies)

    assert np.all(np.diff(result) > 0)


def test_log_mel_rejects_negative_values():
    """Reject negative Mel energies."""
    energies = np.array([1.0, -0.1, 0.5])

    with pytest.raises(ValueError):
        compute_log_mel(energies)


def test_log_mel_rejects_non_finite_values():
    """Reject NaN and infinite Mel energies."""
    for invalid_value in [np.nan, np.inf, -np.inf]:
        energies = np.array([1.0, invalid_value, 0.5])

        with pytest.raises(ValueError):
            compute_log_mel(energies)


@pytest.mark.parametrize("amin", [0.0, -1.0, np.nan, np.inf])
def test_log_mel_rejects_invalid_floor(amin):
    """Reject invalid numerical floor values."""
    with pytest.raises(ValueError):
        compute_log_mel(np.ones(40), amin=amin)


@pytest.mark.parametrize(
    "energies",
    [
        np.array(1.0),
        np.ones((2, 3, 4)),
        np.empty((2, 0)),
    ],
)
def test_log_mel_rejects_invalid_dimensions(energies):
    """Reject unsupported or empty input dimensions."""
    with pytest.raises(ValueError):
        compute_log_mel(energies)

"""Tests for frame-level acoustic feature extraction."""

from types import SimpleNamespace

import numpy as np
import pytest

from caevris_voice.audio.features.acoustic import compute_acoustic_features


def make_feature_result(frames: np.ndarray, magnitude: np.ndarray):
    """Build a minimal feature-result object for deterministic unit tests."""
    frequencies = np.array([0.0, 1000.0, 2000.0])
    power = np.square(magnitude)
    spectrum = SimpleNamespace(
        magnitude=magnitude,
        power=power,
        frequencies=frequencies,
    )
    return SimpleNamespace(frames=frames, spectrum=spectrum)


def test_feature_shapes_and_matrix_column_order():
    """Return one value per frame and five columns in documented order."""
    frames = np.array([[1.0, -1.0, 1.0], [0.5, 0.5, 0.5]])
    magnitude = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 0.0]])
    result = compute_acoustic_features(make_feature_result(frames, magnitude))

    assert result.feature_matrix.shape == (2, 5)
    assert result.rms.shape == (2,)
    assert result.zero_crossing_rate.shape == (2,)
    assert result.spectral_centroid.shape == (2,)
    assert result.spectral_flatness.shape == (2,)
    assert result.spectral_flux.shape == (2,)


def test_rms_and_zero_crossing_rate():
    """Measure frame energy and sign changes from the raw frames."""
    frames = np.array([[1.0, -1.0, 1.0, -1.0], [0.5, 0.5, 0.5, 0.5]])
    magnitude = np.ones((2, 3))
    result = compute_acoustic_features(make_feature_result(frames, magnitude))

    np.testing.assert_allclose(result.rms, [1.0, 0.5])
    np.testing.assert_allclose(result.zero_crossing_rate, [1.0, 0.0])


def test_spectral_centroid_is_frequency_weighted():
    """Place the centroid at the bin carrying all spectral power."""
    frames = np.ones((1, 4))
    magnitude = np.array([[0.0, 2.0, 0.0]])
    result = compute_acoustic_features(make_feature_result(frames, magnitude))

    assert result.spectral_centroid[0] == pytest.approx(1000.0)


def test_spectral_flatness_distinguishes_flat_and_tonal_spectra():
    """Give a flat spectrum a higher flatness than a single-bin spectrum."""
    frames = np.ones((2, 4))
    magnitude = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    result = compute_acoustic_features(make_feature_result(frames, magnitude))

    assert result.spectral_flatness[0] == pytest.approx(1.0)
    assert result.spectral_flatness[1] < result.spectral_flatness[0]


def test_spectral_flux_first_frame_is_zero_and_detects_change():
    """Use zero for the first frame and a positive value after a change."""
    frames = np.ones((3, 4))
    magnitude = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    result = compute_acoustic_features(make_feature_result(frames, magnitude))

    assert result.spectral_flux[0] == 0.0
    assert result.spectral_flux[1] > 0.0
    assert result.spectral_flux[2] == 0.0


@pytest.mark.parametrize("amin", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_amin_is_rejected(amin):
    """Reject invalid numerical floors before feature calculations."""
    frames = np.ones((1, 4))
    magnitude = np.ones((1, 3))

    with pytest.raises(ValueError):
        compute_acoustic_features(
            make_feature_result(frames, magnitude),
            amin=amin,
        )


def test_inconsistent_spectrum_shape_is_rejected():
    """Reject spectral arrays whose frame count does not match the input."""
    frames = np.ones((2, 4))
    magnitude = np.ones((1, 3))

    with pytest.raises(ValueError):
        compute_acoustic_features(make_feature_result(frames, magnitude))

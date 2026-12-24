
"""Tests for CAEVRIS audio windowing."""

import numpy as np
import pytest

from caevris_voice.audio.features.windowing import (
    apply_window,
    create_hann_window,
)


def test_periodic_hann_window_has_expected_values():
    """Verify the coefficients of a periodic Hann window."""
    window = create_hann_window(4)

    expected = np.array(
        [0.0, 0.5, 1.0, 0.5],
        dtype=np.float64,
    )

    np.testing.assert_allclose(window, expected, atol=1e-12)


def test_symmetric_hann_window_has_zero_endpoints():
    """Verify that a symmetric Hann window has zero endpoints."""
    window = create_hann_window(8, periodic=False)

    assert window[0] == pytest.approx(0.0)
    assert window[-1] == pytest.approx(0.0)


def test_symmetric_hann_window_is_symmetric():
    """Verify that symmetric Hann coefficients mirror around the center."""
    window = create_hann_window(16, periodic=False)

    np.testing.assert_allclose(
        window,
        window[::-1],
        atol=1e-12,
    )


def test_periodic_hann_window_is_not_symmetric():
    """Verify that the periodic window does not duplicate its endpoint."""
    window = create_hann_window(8, periodic=True)

    assert window[0] == pytest.approx(0.0)
    assert window[-1] > 0.0


def test_hann_window_values_are_between_zero_and_one():
    """Verify that all Hann coefficients are within the expected range."""
    window = create_hann_window(400)

    assert np.all(window >= 0.0)
    assert np.all(window <= 1.0)


def test_hann_window_with_length_one():
    """Verify the defined behavior for a single-sample window."""
    window = create_hann_window(1)

    np.testing.assert_array_equal(window, [1.0])


@pytest.mark.parametrize(
    "window_length",
    [0, -1, 1.5, True, None],
)
def test_hann_window_rejects_invalid_length(window_length):
    """Verify that invalid window lengths raise ValueError."""
    with pytest.raises(ValueError):
        create_hann_window(window_length)


def test_apply_window_to_single_frame():
    """Verify that a window is correctly applied to one audio frame."""
    frame = np.ones(4, dtype=np.float32)
    window = create_hann_window(4)

    result = apply_window(frame, window)

    expected = np.array(
        [0.0, 0.5, 1.0, 0.5],
        dtype=np.float32,
    )

    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_apply_window_to_multiple_frames():
    """Verify that the window is applied independently to every frame."""
    frames = np.ones((3, 4), dtype=np.float32)
    window = create_hann_window(4)

    result = apply_window(frames, window)

    assert result.shape == (3, 4)

    expected = np.tile(
        np.array([0.0, 0.5, 1.0, 0.5], dtype=np.float32),
        (3, 1),
    )

    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_apply_window_preserves_float32_dtype():
    """Verify that float32 input produces float32 output."""
    frames = np.ones(4, dtype=np.float32)
    window = create_hann_window(4)

    result = apply_window(frames, window)

    assert result.dtype == np.float32


def test_apply_window_preserves_float64_dtype():
    """Verify that float64 input produces float64 output."""
    frames = np.ones(4, dtype=np.float64)
    window = create_hann_window(4)

    result = apply_window(frames, window)

    assert result.dtype == np.float64


def test_apply_window_does_not_modify_input():
    """Verify that applying a window leaves the original frames unchanged."""
    frames = np.ones(4, dtype=np.float32)
    original = frames.copy()

    window = create_hann_window(4)

    apply_window(frames, window)

    np.testing.assert_array_equal(frames, original)


def test_apply_window_rejects_mismatched_lengths():
    """Verify that mismatched frame and window lengths raise ValueError."""
    frames = np.ones(8, dtype=np.float32)
    window = create_hann_window(4)

    with pytest.raises(ValueError):
        apply_window(frames, window)


def test_apply_window_rejects_invalid_dimensions():
    """Verify that unsupported input dimensions raise ValueError."""
    frames = np.ones((2, 3, 4), dtype=np.float32)
    window = create_hann_window(4)

    with pytest.raises(ValueError):
        apply_window(frames, window)


def test_apply_window_rejects_non_finite_samples():
    """Verify that non-finite frame samples raise ValueError."""
    frames = np.array([1.0, np.nan, 2.0, 3.0])
    window = create_hann_window(4)

    with pytest.raises(ValueError):
        apply_window(frames, window)


def test_apply_window_rejects_non_finite_coefficients():
    """Verify that non-finite window coefficients raise ValueError."""
    frames = np.ones(4)
    window = np.array([0.0, 0.5, np.inf, 0.5])

    with pytest.raises(ValueError):
        apply_window(frames, window)

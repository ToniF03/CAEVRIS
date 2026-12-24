
"""Tests for the CAEVRIS audio framing implementation."""

import numpy as np
import pytest

from caevris_voice.audio.features.framing import frame_audio


def test_frame_audio_creates_expected_frames():
    """Verify frame count, frame length, and overlapping samples."""
    audio = np.arange(10, dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=2,
    )

    expected = np.array(
        [
            [0, 1, 2, 3],
            [2, 3, 4, 5],
            [4, 5, 6, 7],
            [6, 7, 8, 9],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(frames, expected)


def test_frame_audio_discards_incomplete_trailing_frame():
    """Verify that incomplete trailing samples are discarded by default."""
    audio = np.arange(11, dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=3,
    )

    assert frames.shape == (3, 4)
    np.testing.assert_array_equal(
        frames[-1],
        np.array([6, 7, 8, 9], dtype=np.float32),
    )


def test_frame_audio_pads_incomplete_trailing_frame():
    """Verify that pad_end includes the final original samples."""
    audio = np.arange(11, dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=3,
        pad_end=True,
    )

    expected = np.array(
        [
            [0, 1, 2, 3],
            [3, 4, 5, 6],
            [6, 7, 8, 9],
            [9, 10, 0, 0],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(frames, expected)


def test_frame_audio_handles_signal_shorter_than_frame():
    """Verify that short signals produce no frames without padding."""
    audio = np.array([1.0, 2.0], dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=2,
    )

    assert frames.shape == (0, 4)


def test_frame_audio_pads_signal_shorter_than_frame():
    """Verify that short signals produce one padded frame when requested."""
    audio = np.array([1.0, 2.0], dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=2,
        pad_end=True,
    )

    expected = np.array(
        [[1.0, 2.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(frames, expected)


def test_frame_audio_handles_empty_signal():
    """Verify that an empty signal produces an empty frame array."""
    frames = frame_audio(
        np.array([], dtype=np.float32),
        frame_length=4,
        hop_length=2,
    )

    assert frames.shape == (0, 4)


def test_frame_audio_preserves_dtype():
    """Verify that the original numeric dtype is preserved."""
    audio = np.arange(8, dtype=np.float64)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=2,
    )

    assert frames.dtype == np.float64


def test_frame_audio_returns_independent_memory():
    """Verify that modifying frames does not modify the source signal."""
    audio = np.arange(8, dtype=np.float32)

    frames = frame_audio(
        audio,
        frame_length=4,
        hop_length=2,
    )

    frames[0, 0] = 999.0

    assert audio[0] == 0.0


@pytest.mark.parametrize(
    ("frame_length", "hop_length"),
    [
        (0, 1),
        (-1, 1),
        (4, 0),
        (4, -1),
        (4.5, 1),
        (4, 1.5),
        (True, 1),
        (4, False),
    ],
)
def test_frame_audio_rejects_invalid_parameters(
    frame_length,
    hop_length,
):
    """Verify that invalid frame and hop lengths raise ValueError."""
    with pytest.raises(ValueError):
        frame_audio(
            np.zeros(100, dtype=np.float32),
            frame_length=frame_length,
            hop_length=hop_length,
        )


def test_frame_audio_rejects_multidimensional_input():
    """Verify that stereo or other multidimensional signals are rejected."""
    audio = np.zeros((100, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        frame_audio(audio, frame_length=10, hop_length=5)


def test_frame_audio_rejects_non_finite_samples():
    """Verify that NaN and infinite samples are rejected."""
    audio = np.array([0.0, 1.0, np.nan, 2.0])

    with pytest.raises(ValueError):
        frame_audio(audio, frame_length=2, hop_length=1)


def test_frame_audio_rejects_non_numeric_input():
    """Verify that non-numeric signals raise TypeError."""
    audio = np.array(["a", "b", "c"])

    with pytest.raises(TypeError):
        frame_audio(audio, frame_length=2, hop_length=1)

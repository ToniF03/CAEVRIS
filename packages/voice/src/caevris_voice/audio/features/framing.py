
"""Audio framing utilities for the CAEVRIS voice pipeline."""

import math

import numpy as np


def frame_audio(
    audio: np.ndarray,
    frame_length: int,
    hop_length: int,
    pad_end: bool = False,
) -> np.ndarray:
    """Split a mono audio signal into overlapping frames.

    Frames are extracted without centering. Each frame starts
    ``hop_length`` samples after the previous frame.

    Args:
        audio: One-dimensional audio signal.
        frame_length: Number of samples in each frame.
        hop_length: Number of samples between consecutive frame starts.
        pad_end: If True, zero-pad the signal so the final frame includes
            the last original sample. If False, discard an incomplete
            trailing frame.

    Returns:
        A two-dimensional array with shape
        (number_of_frames, frame_length).

    Raises:
        ValueError: If the signal is not one-dimensional, contains
            non-finite values, or the frame parameters are invalid.
        TypeError: If the input signal is not numeric.
    """
    signal = np.asarray(audio)

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError("Audio signal must contain numeric values.")

    if signal.ndim != 1:
        raise ValueError("Audio signal must be one-dimensional.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio signal must contain only finite values.")

    if isinstance(frame_length, bool) or not isinstance(
        frame_length, (int, np.integer)
    ):
        raise ValueError("frame_length must be a positive integer.")

    if isinstance(hop_length, bool) or not isinstance(
        hop_length, (int, np.integer)
    ):
        raise ValueError("hop_length must be a positive integer.")

    if frame_length <= 0:
        raise ValueError("frame_length must be greater than zero.")

    if hop_length <= 0:
        raise ValueError("hop_length must be greater than zero.")

    if signal.size < frame_length:
        if not pad_end or signal.size == 0:
            return np.empty((0, frame_length), dtype=signal.dtype)

        padded = np.pad(
            signal,
            (0, frame_length - signal.size),
            mode="constant",
        )
        return padded.reshape(1, frame_length)

    remaining_samples = signal.size - frame_length

    if pad_end:
        number_of_frames = (
            math.ceil(remaining_samples / hop_length) + 1
        )
    else:
        number_of_frames = (
            remaining_samples // hop_length
        ) + 1

    required_samples = (
        (number_of_frames - 1) * hop_length + frame_length
    )

    if required_samples > signal.size:
        signal = np.pad(
            signal,
            (0, required_samples - signal.size),
            mode="constant",
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        signal,
        window_shape=frame_length,
    )

    return windows[::hop_length][:number_of_frames].copy()

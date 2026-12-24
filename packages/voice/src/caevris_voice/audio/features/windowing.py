
"""Window functions for the CAEVRIS audio feature pipeline."""

import numpy as np


def create_hann_window(
    window_length: int,
    periodic: bool = True,
) -> np.ndarray:
    """Create a Hann window for audio signal processing.

    Args:
        window_length: Number of samples in the window.
        periodic: If True, create a periodic window suitable for spectral
            analysis. If False, create a symmetric window.

    Returns:
        A one-dimensional float64 array containing the Hann coefficients.

    Raises:
        ValueError: If window_length is not a positive integer.
    """
    if (
        isinstance(window_length, bool)
        or not isinstance(window_length, (int, np.integer))
        or window_length <= 0
    ):
        raise ValueError("window_length must be a positive integer.")

    if window_length == 1:
        return np.ones(1, dtype=np.float64)

    denominator = window_length if periodic else window_length - 1

    indices = np.arange(window_length, dtype=np.float64)

    return 0.5 * (
        1.0 - np.cos(2.0 * np.pi * indices / denominator)
    )


def apply_window(
    frames: np.ndarray,
    window: np.ndarray,
) -> np.ndarray:
    """Apply a window function to one frame or a matrix of audio frames.

    The window is applied along the last axis. The input arrays are not
    modified. The output uses at least float32 precision.

    Args:
        frames: Audio data with shape (frame_length,) or
            (number_of_frames, frame_length).
        window: One-dimensional window coefficients matching the
            frame length.

    Returns:
        Windowed audio data with the same shape as the input.

    Raises:
        TypeError: If either input contains non-numeric data.
        ValueError: If dimensions, lengths, or sample values are invalid.
    """
    audio = np.asarray(frames)
    coefficients = np.asarray(window)

    if not np.issubdtype(audio.dtype, np.number):
        raise TypeError("Frames must contain numeric values.")

    if not np.issubdtype(coefficients.dtype, np.number):
        raise TypeError("Window must contain numeric values.")

    if audio.ndim not in (1, 2):
        raise ValueError("Frames must be one- or two-dimensional.")

    if coefficients.ndim != 1:
        raise ValueError("Window must be one-dimensional.")

    if audio.shape[-1] != coefficients.size:
        raise ValueError(
            "Window length must match the frame length."
        )

    if coefficients.size == 0:
        raise ValueError("Window must not be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Frames must contain only finite values.")

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Window must contain only finite values.")

    output_dtype = np.result_type(audio.dtype, np.float32)

    audio = audio.astype(output_dtype, copy=False)
    coefficients = coefficients.astype(output_dtype, copy=False)

    return audio * coefficients

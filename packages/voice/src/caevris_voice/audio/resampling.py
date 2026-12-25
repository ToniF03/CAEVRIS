"""High-quality mono audio resampling using a windowed-sinc FIR filter."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def resample_audio(
    audio: NDArray[np.floating],
    original_sample_rate: int,
    target_sample_rate: int,
    *,
    filter_half_length: int = 16,
    beta: float = 8.6,
    chunk_size: int = 4096,
) -> NDArray[np.float32]:
    """Resample normalized mono audio with anti-alias filtering.

    The implementation evaluates a finite, Kaiser-windowed sinc interpolation
    kernel directly at each output position. It uses a low-pass cutoff that
    adapts to downsampling, so frequencies above the target Nyquist frequency
    are attenuated before decimation.

    Args:
        audio: Non-empty, finite, one-dimensional floating-point audio.
        original_sample_rate: Sample rate of ``audio`` in samples per second.
        target_sample_rate: Desired sample rate in samples per second.
        filter_half_length: Half-width of the low-pass kernel in input-sample
            units at the effective cutoff. Larger values improve stop-band
            rejection at the cost of computation.
        beta: Kaiser-window shape parameter. Larger values generally improve
            stop-band attenuation while widening the transition band.
        chunk_size: Number of output samples evaluated per processing chunk.

    Returns:
        A new mono ``float32`` array at ``target_sample_rate``. The output
        length is rounded to the nearest sample, preserving duration to within
        half an output sample.

    Raises:
        TypeError: If audio or integer parameters have unsupported types.
        ValueError: If the signal or any parameter is invalid.
    """
    if not isinstance(audio, np.ndarray):
        raise TypeError("audio must be a NumPy array")
    if audio.ndim != 1:
        raise ValueError("audio must be a one-dimensional mono signal")
    if audio.size == 0:
        raise ValueError("audio must not be empty")
    if not np.issubdtype(audio.dtype, np.floating):
        raise TypeError("audio must use a floating-point dtype")
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio must contain only finite values")

    for name, value in (
        ("original_sample_rate", original_sample_rate),
        ("target_sample_rate", target_sample_rate),
        ("filter_half_length", filter_half_length),
        ("chunk_size", chunk_size),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    if isinstance(beta, bool) or not isinstance(beta, (int, float, np.number)):
        raise TypeError("beta must be a real number")
    if not math.isfinite(float(beta)) or beta < 0:
        raise ValueError("beta must be finite and non-negative")

    signal = np.asarray(audio, dtype=np.float64)

    if original_sample_rate == target_sample_rate:
        return signal.astype(np.float32, copy=True)

    ratio = target_sample_rate / original_sample_rate
    output_length = max(1, int(math.floor(audio.size * ratio + 0.5)))
    cutoff = min(1.0, ratio)
    radius = filter_half_length / cutoff
    offset_limit = int(math.ceil(radius))
    offsets = np.arange(-offset_limit, offset_limit + 1, dtype=np.int64)
    window_denominator = np.i0(float(beta))

    output = np.empty(output_length, dtype=np.float32)

    for chunk_start in range(0, output_length, chunk_size):
        chunk_end = min(chunk_start + chunk_size, output_length)
        output_indices = np.arange(chunk_start, chunk_end, dtype=np.float64)
        input_positions = output_indices / ratio
        centers = np.floor(input_positions).astype(np.int64)
        sample_indices = centers[:, None] + offsets[None, :]
        distances = input_positions[:, None] - sample_indices

        inside_window = np.abs(distances) <= radius
        normalized_distance = np.clip(distances / radius, -1.0, 1.0)
        window = (
            np.i0(float(beta) * np.sqrt(1.0 - normalized_distance**2))
            / window_denominator
        )
        weights = cutoff * np.sinc(cutoff * distances) * window
        weights *= inside_window

        valid_indices = (sample_indices >= 0) & (sample_indices < signal.size)
        safe_indices = np.clip(sample_indices, 0, signal.size - 1)
        weights *= valid_indices

        weight_sums = np.sum(weights, axis=1)
        if np.any(np.abs(weight_sums) < 1e-12):
            raise RuntimeError("resampling filter produced a zero-weight output")
        weights /= weight_sums[:, None]

        output[chunk_start:chunk_end] = np.sum(
            signal[safe_indices] * weights,
            axis=1,
        ).astype(np.float32)

    return output

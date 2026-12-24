
"""Generate deterministic synthetic audio signals for testing."""

import numpy as np
import numpy.typing as npt


def generate_silence(
    duration: float,
    sample_rate: int = 16000,
) -> npt.NDArray[np.float32]:
    """Generate digital silence.

    Args:
        duration: Signal duration in seconds.
        sample_rate: Number of samples per second.

    Returns:
        A float32 array containing only zeros.
    """
    _validate_parameters(duration, sample_rate)

    sample_count = round(duration * sample_rate)

    return np.zeros(sample_count, dtype=np.float32)


def generate_white_noise(
    duration: float,
    dbfs: float,
    sample_rate: int = 16000,
    seed: int = 42,
) -> npt.NDArray[np.float32]:
    """Generate deterministic white noise with a target RMS level.

    Args:
        duration: Signal duration in seconds.
        dbfs: Target RMS level in dBFS.
        sample_rate: Number of samples per second.
        seed: Random seed for reproducibility.

    Returns:
        A normalized float32 noise signal.
    """
    _validate_parameters(duration, sample_rate)

    if not np.isfinite(dbfs) or dbfs > 0.0:
        raise ValueError("dBFS must be finite and at most 0.")

    sample_count = round(duration * sample_rate)
    rng = np.random.default_rng(seed)

    noise = rng.standard_normal(sample_count)

    current_rms = np.sqrt(np.mean(np.square(noise)))

    target_rms = 10.0 ** (dbfs / 20.0)

    noise = noise * (target_rms / current_rms)

    return noise.astype(np.float32)


def generate_tone(
    duration: float,
    dbfs: float,
    frequency: float = 440.0,
    sample_rate: int = 16000,
) -> npt.NDArray[np.float32]:
    """Generate a sine wave with a defined RMS level.

    Args:
        duration: Signal duration in seconds.
        dbfs: Target RMS level in dBFS.
        frequency: Sine wave frequency in Hz.
        sample_rate: Number of samples per second.

    Returns:
        A float32 sine wave.
    """
    _validate_parameters(duration, sample_rate)

    if not np.isfinite(dbfs) or dbfs > 0.0:
        raise ValueError("dBFS must be finite and at most 0.")

    if not np.isfinite(frequency) or not 0.0 < frequency < sample_rate / 2:
        raise ValueError("Frequency must be between zero and Nyquist.")

    sample_count = round(duration * sample_rate)

    time = np.arange(sample_count) / sample_rate

    target_rms = 10.0 ** (dbfs / 20.0)
    amplitude = target_rms * np.sqrt(2.0)

    signal = amplitude * np.sin(2.0 * np.pi * frequency * time)

    return signal.astype(np.float32)


def generate_speech_like_signal(
    duration: float,
    dbfs: float,
    sample_rate: int = 16000,
) -> npt.NDArray[np.float32]:
    """Generate a deterministic harmonic signal with amplitude modulation.

    This is an artificial test signal, not recorded or synthesized speech.

    Args:
        duration: Signal duration in seconds.
        dbfs: Approximate target RMS level in dBFS.
        sample_rate: Number of samples per second.

    Returns:
        A float32 harmonic signal with a varying amplitude envelope.
    """
    _validate_parameters(duration, sample_rate)

    if not np.isfinite(dbfs) or dbfs > 0.0:
        raise ValueError("dBFS must be finite and at most 0.")

    sample_count = round(duration * sample_rate)
    time = np.arange(sample_count) / sample_rate

    carrier = (
        np.sin(2.0 * np.pi * 140.0 * time)
        + 0.5 * np.sin(2.0 * np.pi * 280.0 * time)
        + 0.25 * np.sin(2.0 * np.pi * 420.0 * time)
    )

    envelope = 0.35 + 0.65 * np.square(
        np.sin(2.0 * np.pi * 3.0 * time)
    )

    signal = carrier * envelope

    current_rms = np.sqrt(np.mean(np.square(signal)))
    target_rms = 10.0 ** (dbfs / 20.0)

    signal = signal * (target_rms / current_rms)

    return signal.astype(np.float32)


def split_into_blocks(
    audio: npt.ArrayLike,
    block_size: int,
) -> list[npt.NDArray[np.float32]]:
    """Split an audio signal into consecutive blocks.

    The final block may contain fewer samples than the requested block size.

    Args:
        audio: Input audio samples.
        block_size: Number of samples per block.

    Returns:
        A list of consecutive float32 audio blocks.
    """
    samples = np.asarray(audio, dtype=np.float32)

    if samples.ndim != 1:
        raise ValueError("Audio must be a one-dimensional array.")

    if samples.size == 0:
        raise ValueError("Audio must not be empty.")

    if block_size <= 0:
        raise ValueError("Block size must be positive.")

    return [
        samples[start:start + block_size]
        for start in range(0, samples.size, block_size)
    ]


def _validate_parameters(
    duration: float,
    sample_rate: int,
) -> None:
    """Validate common signal generation parameters."""
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("Duration must be finite and positive.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

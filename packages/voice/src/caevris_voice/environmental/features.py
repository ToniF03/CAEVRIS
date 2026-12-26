"""Deterministic NumPy log-Mel feature extraction for environmental audio."""

from __future__ import annotations

from dataclasses import dataclass
import wave
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class LogMelConfig:
    """Configure fixed-shape log-Mel features for the first sound classifier."""

    sample_rate: int = 16_000
    clip_seconds: float = 2.0
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512
    n_mels: int = 64
    f_min: float = 40.0
    f_max: float = 8_000.0
    amin: float = 1e-10

    def validate(self) -> None:
        """Reject feature settings that cannot produce valid filterbanks."""
        if self.sample_rate <= 0 or self.clip_seconds <= 0:
            raise ValueError("sample_rate and clip_seconds must be positive.")
        if self.frame_ms <= 0 or self.hop_ms <= 0:
            raise ValueError("frame_ms and hop_ms must be positive.")
        if self.n_fft <= 0 or self.n_mels <= 0:
            raise ValueError("n_fft and n_mels must be positive.")
        if self.f_min < 0 or self.f_max <= self.f_min or self.f_max > self.sample_rate / 2:
            raise ValueError("Frequency bounds must satisfy 0 <= f_min < f_max <= Nyquist.")


def read_pcm16_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed mono PCM16 WAV file into normalized float32 audio."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 WAV: {path}")
        if wav_file.getcomptype() != "NONE":
            raise ValueError(f"Compressed WAV is not supported: {path}")
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError(f"WAV contains no samples: {path}")
    return audio, sample_rate


def _hz_to_mel(frequencies: np.ndarray) -> np.ndarray:
    """Convert frequencies in hertz to the HTK mel scale."""
    return 2595.0 * np.log10(1.0 + frequencies / 700.0)


def _mel_filterbank(config: LogMelConfig) -> np.ndarray:
    """Build triangular Mel filters over the one-sided FFT spectrum."""
    fft_frequencies = np.linspace(0.0, config.sample_rate / 2, config.n_fft // 2 + 1)
    mel_edges = np.linspace(
        _hz_to_mel(np.array([config.f_min]))[0],
        _hz_to_mel(np.array([config.f_max]))[0],
        config.n_mels + 2,
    )
    hz_edges = 700.0 * (10.0 ** (mel_edges / 2595.0) - 1.0)
    bank = np.zeros((config.n_mels, fft_frequencies.size), dtype=np.float32)
    for index in range(config.n_mels):
        left, center, right = hz_edges[index:index + 3]
        rising = (fft_frequencies - left) / max(center - left, 1e-12)
        falling = (right - fft_frequencies) / max(right - center, 1e-12)
        bank[index] = np.maximum(0.0, np.minimum(rising, falling))
    return bank


def prepare_clip(audio: np.ndarray, config: LogMelConfig) -> np.ndarray:
    """Pad short clips or center-crop long clips to a fixed sample count."""
    settings = config
    target_samples = round(settings.sample_rate * settings.clip_seconds)
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("audio must be a non-empty finite mono array.")
    if samples.size < target_samples:
        missing = target_samples - samples.size
        left = missing // 2
        samples = np.pad(samples, (left, missing - left))
    elif samples.size > target_samples:
        start = (samples.size - target_samples) // 2
        samples = samples[start:start + target_samples]
    return np.ascontiguousarray(samples, dtype=np.float32)


def extract_log_mel(audio: np.ndarray, config: LogMelConfig | None = None) -> np.ndarray:
    """Extract a fixed-shape log-Mel spectrogram using NumPy only."""
    settings = config or LogMelConfig()
    settings.validate()
    samples = prepare_clip(audio, settings)
    frame_size = round(settings.sample_rate * settings.frame_ms / 1000.0)
    hop_size = round(settings.sample_rate * settings.hop_ms / 1000.0)
    if frame_size > settings.n_fft:
        raise ValueError("n_fft must be at least as large as the analysis frame.")
    starts = np.arange(0, samples.size - frame_size + 1, hop_size)
    frames = np.stack([samples[start:start + frame_size] for start in starts])
    frames *= np.hanning(frame_size).astype(np.float32)[None, :]
    spectrum = np.fft.rfft(frames, n=settings.n_fft, axis=1)
    power = (np.abs(spectrum) ** 2).astype(np.float32) / settings.n_fft
    mel_power = power @ _mel_filterbank(settings).T
    return np.log(np.maximum(mel_power, settings.amin)).astype(np.float32)

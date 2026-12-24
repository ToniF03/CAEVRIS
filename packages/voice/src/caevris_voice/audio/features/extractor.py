
"""Complete audio feature extraction pipeline for CAEVRIS."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .framing import frame_audio
from .windowing import apply_window, create_hann_window
from .spectrum import Spectrum, compute_spectrum
from .mel import (
    MelFilterbank,
    apply_mel_filterbank,
    create_mel_filterbank,
)
from .log_mel import compute_log_mel


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Configure the audio feature extraction pipeline."""

    sample_rate: int = 16000
    frame_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    n_fft: int = 400
    n_mels: int = 40
    f_min: float = 0.0
    f_max: float | None = None
    amin: float = 1e-10
    pad_end: bool = False

    def validate(self) -> None:
        """Validate feature extraction parameters and derived dimensions."""
        if isinstance(self.sample_rate, bool) or not isinstance(
            self.sample_rate, int
        ):
            raise ValueError("Sample rate must be an integer.")

        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        for name, value in (
            ("frame_length_ms", self.frame_length_ms),
            ("hop_length_ms", self.hop_length_ms),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

        frame_samples = self.frame_length_ms * self.sample_rate / 1000
        hop_samples = self.hop_length_ms * self.sample_rate / 1000

        if not frame_samples.is_integer() or not hop_samples.is_integer():
            raise ValueError(
                "Frame and hop durations must resolve to integer sample counts."
            )

        if self.n_fft < int(frame_samples):
            raise ValueError("FFT length must not be smaller than frame length.")

        if isinstance(self.n_fft, bool) or not isinstance(self.n_fft, int):
            raise ValueError("FFT length must be an integer.")

        if isinstance(self.n_mels, bool) or not isinstance(self.n_mels, int):
            raise ValueError("Number of Mel filters must be an integer.")

        if self.n_mels <= 0:
            raise ValueError("Number of Mel filters must be positive.")

        if not np.isfinite(self.f_min) or self.f_min < 0:
            raise ValueError("Minimum frequency must be finite and non-negative.")

        effective_f_max = (
            self.sample_rate / 2 if self.f_max is None else self.f_max
        )

        if not np.isfinite(effective_f_max):
            raise ValueError("Maximum frequency must be finite.")

        if effective_f_max <= self.f_min:
            raise ValueError("Maximum frequency must exceed minimum frequency.")

        if effective_f_max > self.sample_rate / 2:
            raise ValueError("Maximum frequency exceeds Nyquist frequency.")

        if not np.isfinite(self.amin) or self.amin <= 0:
            raise ValueError("amin must be finite and positive.")

        if not isinstance(self.pad_end, bool):
            raise ValueError("pad_end must be a boolean.")

    @property
    def frame_length_samples(self) -> int:
        """Return the frame length in samples."""
        return round(self.frame_length_ms * self.sample_rate / 1000)

    @property
    def hop_length_samples(self) -> int:
        """Return the frame hop in samples."""
        return round(self.hop_length_ms * self.sample_rate / 1000)


@dataclass(frozen=True, slots=True)
class FeatureResult:
    """Store intermediate and final results of feature extraction."""

    frames: NDArray[np.float64]
    spectrum: Spectrum
    mel_energies: NDArray[np.float64]
    log_mel: NDArray[np.float64]


class FeatureExtractor:
    """Convert raw mono audio into logarithmic Mel features."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        """Initialize reusable windows and Mel filterbank."""
        self.config = config or FeatureConfig()
        self.config.validate()

        self.window = create_hann_window(
            self.config.frame_length_samples,
            periodic=True,
        )

        self.filterbank: MelFilterbank = create_mel_filterbank(
            sample_rate=self.config.sample_rate,
            fft_length=self.config.n_fft,
            n_mels=self.config.n_mels,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
        )

    def extract(self, audio: NDArray) -> FeatureResult:
        """Extract Log-Mel features from a mono audio signal."""
        signal = np.asarray(audio)

        if signal.ndim != 1:
            raise ValueError("Audio input must be a one-dimensional mono signal.")

        if not np.issubdtype(signal.dtype, np.number):
            raise ValueError("Audio input must be numeric.")

        if signal.size == 0:
            raise ValueError("Audio input must not be empty.")

        signal = signal.astype(np.float64, copy=False)

        if not np.all(np.isfinite(signal)):
            raise ValueError("Audio input must contain finite values.")

        frames = frame_audio(
            signal,
            frame_length=self.config.frame_length_samples,
            hop_length=self.config.hop_length_samples,
            pad_end=self.config.pad_end,
        )

        if frames.shape[0] == 0:
            raise ValueError(
                "Audio signal is too short to produce a complete frame."
            )

        windowed_frames = apply_window(frames, self.window)

        spectrum = compute_spectrum(
            windowed_frames,
            sample_rate=self.config.sample_rate,
            window_sum=float(np.sum(self.window)),
            n_fft=self.config.n_fft,
        )

        mel_energies = apply_mel_filterbank(
            spectrum.power,
            self.filterbank,
        )

        log_mel = compute_log_mel(
            mel_energies,
            amin=self.config.amin,
        )

        return FeatureResult(
            frames=frames,
            spectrum=spectrum,
            mel_energies=mel_energies,
            log_mel=log_mel,
        )

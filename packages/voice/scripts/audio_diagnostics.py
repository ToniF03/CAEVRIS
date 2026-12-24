
"""Audio recording and feature diagnostics for CAEVRIS."""

import argparse
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from caevris_voice.audio.features.extractor import (
    FeatureConfig,
    FeatureExtractor,
)


SAMPLE_RATE = 16000
DEFAULT_DURATION = 5.0


def list_input_devices() -> None:
    """Print all available audio input devices."""
    devices = sd.query_devices()

    print("\nAvailable audio input devices:")
    print("-" * 65)

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            print(
                f"[{index}] {device['name']} "
                f"(channels: {device['max_input_channels']}, "
                f"sample rate: {device['default_samplerate']:.0f} Hz)"
            )

    print("-" * 65)


def record_audio(
    duration: float,
    device: int | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Record mono audio from the selected microphone."""
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Recording duration must be positive.")

    sample_count = round(duration * sample_rate)

    print(f"\nRecording for {duration:.1f} seconds...")
    print("Speak normally into your microphone.")

    recording = sd.rec(
        frames=sample_count,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
    )

    sd.wait()

    audio = recording[:, 0].copy()

    print("Recording completed.")

    return audio


def save_wav(
    audio: np.ndarray,
    output_path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Save mono floating-point audio as a 16-bit PCM WAV file."""
    signal = np.asarray(audio, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal.")

    if signal.size == 0:
        raise ValueError("Audio must not be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains non-finite values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert normalized floating-point samples into signed PCM16.
    pcm = np.round(
        np.clip(signal, -1.0, 1.0) * 32767.0
    ).astype("<i2")

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)  # pylint: disable=no-member
        wav_file.setsampwidth(2)  # pylint: disable=no-member
        wav_file.setframerate(sample_rate)  # pylint: disable=no-member
        wav_file.writeframes(pcm.tobytes())  # pylint: disable=no-member

    print(f"Saved recording: {output_path}")


def load_wav(
    input_path: Path,
    expected_sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load a 16-bit PCM WAV file and convert it into mono float32 audio."""
    with wave.open(str(input_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()

        if compression != "NONE":
            raise ValueError("Compressed WAV files are not supported.")

        if sample_width != 2:
            raise ValueError("Only 16-bit PCM WAV files are supported.")

        if sample_rate != expected_sample_rate:
            raise ValueError(
                f"Expected {expected_sample_rate} Hz, "
                f"received {sample_rate} Hz. "
                "Resampling is not implemented yet."
            )

        raw_audio = wav_file.readframes(frame_count)

    audio = np.frombuffer(raw_audio, dtype="<i2")

    if channels > 1:
        audio = audio.reshape(-1, channels)
        audio = audio.astype(np.float32).mean(axis=1)
    else:
        audio = audio.astype(np.float32)

    if audio.size == 0:
        raise ValueError("WAV file contains no audio samples.")

    return audio / 32768.0



def calculate_audio_metrics(
    audio: np.ndarray,
    frames: np.ndarray,
    spectrum: object,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Calculate global, frame-based, noise, and spectral audio metrics."""
    signal = np.asarray(audio, dtype=np.float64)
    frame_data = np.asarray(frames, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Expected a non-empty mono audio signal.")

    if frame_data.ndim != 2 or frame_data.shape[0] == 0:
        raise ValueError("Expected a non-empty collection of audio frames.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains non-finite values.")

    if not np.all(np.isfinite(frame_data)):
        raise ValueError("Frames contain non-finite values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    rms = float(np.sqrt(np.mean(signal**2)))
    peak = float(np.max(np.abs(signal)))

    dbfs = (
        float(20.0 * np.log10(rms))
        if rms > 0
        else float("-inf")
    )

    clipping_ratio = float(np.mean(np.abs(signal) >= 0.999))

    # Calculate the RMS level of each overlapping frame.
    frame_rms = np.sqrt(np.mean(frame_data**2, axis=1))
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))

    # Estimate the background level using the lower 20th percentile.
    noise_floor_dbfs = float(np.percentile(frame_dbfs, 20))

    # Use a relative threshold, with a conservative lower limit.
    active_threshold_dbfs = max(
        -60.0,
        noise_floor_dbfs + 12.0,
    )

    active_mask = frame_dbfs >= active_threshold_dbfs
    active_ratio = float(np.mean(active_mask))

    if np.any(active_mask):
        active_frames = frame_data[active_mask]
        active_rms = float(
            np.sqrt(np.mean(active_frames**2))
        )
        active_rms_dbfs = (
            float(20.0 * np.log10(active_rms))
            if active_rms > 0
            else float("-inf")
        )
        estimated_snr_db = active_rms_dbfs - noise_floor_dbfs
    else:
        active_rms_dbfs = float("-inf")
        estimated_snr_db = float("nan")

    # Calculate the spectral centroid for every frame.
    power = np.asarray(spectrum.power, dtype=np.float64)
    frequencies = np.asarray(spectrum.frequencies, dtype=np.float64)

    if power.ndim != 2 or power.shape[1] != frequencies.size:
        raise ValueError("Spectrum dimensions are inconsistent.")

    total_power = np.sum(power, axis=1)
    weighted_frequency = np.sum(
        power * frequencies[np.newaxis, :],
        axis=1,
    )

    valid_frames = total_power > 0

    if np.any(valid_frames):
        centroids = (
            weighted_frequency[valid_frames]
            / total_power[valid_frames]
        )
        spectral_centroid_hz = float(np.mean(centroids))
    else:
        spectral_centroid_hz = 0.0

    return {
        "rms": rms,
        "peak": peak,
        "dbfs": dbfs,
        "clipping_ratio": clipping_ratio,
        "duration": signal.size / sample_rate,
        "noise_floor_dbfs": noise_floor_dbfs,
        "active_threshold_dbfs": active_threshold_dbfs,
        "active_rms_dbfs": active_rms_dbfs,
        "active_ratio": active_ratio,
        "estimated_snr_db": estimated_snr_db,
        "spectral_centroid_hz": spectral_centroid_hz,
    }


def print_audio_metrics(metrics: dict[str, float]) -> None:
    """Print a readable summary of the recording metrics."""
    print("\nAudio diagnostics")
    print("-" * 50)
    print(f"Duration:             {metrics['duration']:.2f} s")
    print(f"Global RMS:           {metrics['rms']:.6f}")
    print(f"Global level:         {metrics['dbfs']:.2f} dBFS")
    print(f"Peak:                 {metrics['peak']:.6f}")
    print(f"Clipping ratio:       {metrics['clipping_ratio'] * 100:.4f} %")
    print()
    print(f"Estimated noise floor:{metrics['noise_floor_dbfs']:>9.2f} dBFS")
    print(f"Active threshold:     {metrics['active_threshold_dbfs']:>9.2f} dBFS")
    print(f"Active RMS:           {metrics['active_rms_dbfs']:>9.2f} dBFS")
    print(f"Active frame ratio:   {metrics['active_ratio'] * 100:>8.2f} %")

    snr = metrics["estimated_snr_db"]
    if np.isfinite(snr):
        print(f"Estimated SNR:        {snr:>9.2f} dB")
    else:
        print("Estimated SNR:        not available")

    print(f"Spectral centroid:    {metrics['spectral_centroid_hz']:>9.1f} Hz")
    print("-" * 50)


def plot_features(
    audio: np.ndarray,
    log_mel: np.ndarray,
    center_frequencies: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = 160,
) -> None:
    """Plot the waveform and its corresponding Log-Mel spectrogram."""
    if plt is None:
        raise RuntimeError(
            "Matplotlib is required for visualization. "
            "Install it with: uv add --directory packages/voice matplotlib"
        )

    signal = np.asarray(audio)
    duration = signal.size / sample_rate
    time_axis = np.arange(signal.size) / sample_rate

    mel_duration = log_mel.shape[0] * hop_length / sample_rate

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        constrained_layout=True,
    )

    # Waveform.
    axes[0].plot(time_axis, signal, linewidth=0.5)
    axes[0].set_title("Audio Waveform")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, duration)
    axes[0].grid(True, alpha=0.3)

    # Log-Mel spectrogram.
    image = axes[1].imshow(
        log_mel.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[
            0,
            mel_duration,
            0,
            log_mel.shape[1],
        ],
    )

    axes[1].set_title("CAEVRIS Log-Mel Spectrogram")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Mel filter center frequency")

    # Show selected Mel filter center frequencies as labels.
    tick_indices = np.linspace(
        0,
        len(center_frequencies) - 1,
        min(8, len(center_frequencies)),
        dtype=int,
    )

    axes[1].set_yticks(tick_indices + 0.5)
    axes[1].set_yticklabels(
        [
            f"{center_frequencies[index]:.0f} Hz"
            for index in tick_indices
        ]
    )

    figure.colorbar(
        image,
        ax=axes[1],
        label="Log10 Mel Energy",
    )

    plt.show()



def run_diagnostics(
    audio: np.ndarray,
    output_path: Path | None = None,
) -> None:
    """Run feature extraction, calculate metrics, and display diagnostics."""
    if output_path is not None:
        save_wav(audio, output_path)

    config = FeatureConfig(
        sample_rate=SAMPLE_RATE,
        frame_length_ms=25.0,
        hop_length_ms=10.0,
        n_fft=400,
        n_mels=40,
    )

    extractor = FeatureExtractor(config)

    print("\nExtracting Log-Mel features...")

    result = extractor.extract(audio)

    metrics = calculate_audio_metrics(
        audio=audio,
        frames=result.frames,
        spectrum=result.spectrum,
        sample_rate=config.sample_rate,
    )

    print_audio_metrics(metrics)

    print(f"Frames:           {result.frames.shape}")
    print(f"Spectrum:         {result.spectrum.power.shape}")
    print(f"Mel energies:     {result.mel_energies.shape}")
    print(f"Log-Mel features: {result.log_mel.shape}")

    plot_features(
        audio=audio,
        log_mel=result.log_mel,
        center_frequencies=extractor.filterbank.center_frequencies,
        sample_rate=config.sample_rate,
        hop_length=config.hop_length_samples,
    )


def main() -> None:
    """Parse command-line arguments and execute audio diagnostics."""
    parser = argparse.ArgumentParser(
        description="CAEVRIS Audio Diagnostics Tool"
    )

    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices.",
    )

    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Audio input device index.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help="Recording duration in seconds.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Analyze an existing 16-bit PCM WAV file instead of recording.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/caevris_test.wav"),
        help="Output WAV file for microphone recordings.",
    )

    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return

    if args.input is not None:
        print(f"Loading WAV file: {args.input}")
        audio = load_wav(args.input)
        output_path = None
    else:
        audio = record_audio(
            duration=args.duration,
            device=args.device,
        )
        output_path = args.output

    run_diagnostics(
        audio=audio,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()

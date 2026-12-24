
"""Evaluate CAEVRIS adaptive voice activity detection on recorded sessions."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMonitor


SAMPLE_RATE = 16000
BLOCK_SIZE = 320

SEGMENT_NAMES = (
    "silence",
    "normal",
    "whisper",
    "distance",
)


def load_wav(path: Path) -> np.ndarray:
    """Load a mono or multichannel 16-bit PCM WAV file as mono float32."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getcomptype() != "NONE":
            raise ValueError(f"{path.name}: compressed WAV is unsupported.")

        if wav_file.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16-bit PCM.")

        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"{path.name}: expected {SAMPLE_RATE} Hz, "
                f"received {wav_file.getframerate()} Hz."
            )

        channels = wav_file.getnchannels()
        frame_count = wav_file.getnframes()
        raw_audio = wav_file.readframes(frame_count)

    if channels <= 0:
        raise ValueError(f"{path.name}: invalid channel count.")

    audio = np.frombuffer(raw_audio, dtype="<i2")

    if audio.size == 0:
        raise ValueError(f"{path.name}: audio file is empty.")

    if audio.size % channels != 0:
        raise ValueError(f"{path.name}: incomplete audio frame.")

    if channels > 1:
        audio = audio.reshape(-1, channels)
        audio = audio.astype(np.float32).mean(axis=1)
    else:
        audio = audio.astype(np.float32)

    return audio / 32768.0


def split_into_blocks(
    audio: np.ndarray,
    block_size: int = BLOCK_SIZE,
) -> list[np.ndarray]:
    """Split mono audio into fixed-size blocks, padding the final block."""
    signal = np.asarray(audio)

    if signal.ndim != 1:
        raise ValueError("Audio must be mono.")

    if signal.size == 0:
        raise ValueError("Audio must not be empty.")

    if block_size <= 0:
        raise ValueError("Block size must be positive.")

    blocks = []

    for start in range(0, signal.size, block_size):
        block = signal[start:start + block_size]

        if block.size < block_size:
            block = np.pad(
                block,
                (0, block_size - block.size),
                mode="constant",
            )

        blocks.append(block)

    return blocks


def evaluate_segment(
    audio: np.ndarray,
    name: str,
    monitor: AudioMonitor,
    detector: AdaptiveAudioActivityDetector,
) -> dict:
    """Evaluate one recording segment using a shared VAD instance."""
    blocks = split_into_blocks(audio)

    active_blocks = 0
    speech_starts = 0
    speech_ends = 0
    state_transitions = 0
    previous_state = None

    for block in blocks:
        metrics = monitor.analyze(block)
        result = detector.process(metrics)

        if result.is_speech:
            active_blocks += 1

        if result.speech_started:
            speech_starts += 1

        if result.speech_ended:
            speech_ends += 1

        current_state = getattr(
            result.state,
            "value",
            str(result.state),
        )

        if (
            previous_state is not None
            and current_state != previous_state
        ):
            state_transitions += 1

        previous_state = current_state

    processed_blocks = len(blocks)
    active_ratio = active_blocks / processed_blocks

    return {
        "name": name,
        "duration_seconds": len(audio) / SAMPLE_RATE,
        "processed_blocks": processed_blocks,
        "active_blocks": active_blocks,
        "active_ratio": active_ratio,
        "speech_starts": speech_starts,
        "speech_ends": speech_ends,
        "state_transitions": state_transitions,
    }


def evaluate_session(input_dir: Path) -> dict:
    """Evaluate all calibration recordings with one persistent VAD instance."""
    monitor = AudioMonitor()

    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=1.0,
        noise_alpha=0.05,
        start_margin_db=12.0,
        stop_margin_db=6.0,
    )

    results = []

    for name in SEGMENT_NAMES:
        path = input_dir / f"{name}.wav"

        if not path.exists():
            raise FileNotFoundError(
                f"Required recording not found: {path}"
            )

        print(f"\nProcessing {name}...")

        audio = load_wav(path)

        result = evaluate_segment(
            audio=audio,
            name=name,
            monitor=monitor,
            detector=detector,
        )

        results.append(result)

    silence_result = results[0]

    report = {
        "sample_rate": SAMPLE_RATE,
        "block_size": BLOCK_SIZE,
        "block_duration_ms": BLOCK_SIZE / SAMPLE_RATE * 1000,
        "vad_configuration": {
            "calibration_duration_seconds": 1.0,
            "noise_alpha": 0.05,
            "start_margin_db": 12.0,
            "stop_margin_db": 6.0,
        },
        "false_activations_during_silence": (
            silence_result["speech_starts"]
        ),
        "silence_active_blocks": silence_result["active_blocks"],
        "segments": results,
    }

    return report


def print_report(report: dict) -> None:
    """Print a compact summary of the VAD evaluation."""
    print("\n" + "=" * 76)
    print("CAEVRIS VAD EVALUATION")
    print("=" * 76)

    print(
        f"{'Segment':<12}"
        f"{'Blocks':>10}"
        f"{'Active':>10}"
        f"{'Active %':>12}"
        f"{'Starts':>10}"
        f"{'Ends':>10}"
    )

    print("-" * 76)

    for segment in report["segments"]:
        print(
            f"{segment['name']:<12}"
            f"{segment['processed_blocks']:>10}"
            f"{segment['active_blocks']:>10}"
            f"{segment['active_ratio'] * 100:>11.2f}%"
            f"{segment['speech_starts']:>10}"
            f"{segment['speech_ends']:>10}"
        )

    print("-" * 76)

    print(
        "False activations during silence:",
        report["false_activations_during_silence"],
    )

    print(
        "Active blocks during silence:",
        report["silence_active_blocks"],
    )

    print("=" * 76)


def main() -> None:
    """Parse command-line arguments and execute the VAD evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate the CAEVRIS adaptive VAD."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("recordings/calibration"),
        help="Directory containing the four calibration WAV files.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/calibration/vad_report.json"),
        help="Path for the JSON evaluation report.",
    )

    args = parser.parse_args()

    report = evaluate_session(args.input)

    print_report(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()

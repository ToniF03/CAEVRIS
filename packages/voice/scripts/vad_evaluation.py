"""Evaluate and trace CAEVRIS adaptive voice activity detection."""

import argparse
import csv
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMonitor


SAMPLE_RATE = 16000
BLOCK_SIZE = 320
SEGMENT_NAMES = ("silence", "normal", "whisper", "distance")

TRACE_FIELDS = (
    "segment",
    "block_index",
    "segment_time_seconds",
    "session_time_seconds",
    "dbfs",
    "noise_floor_dbfs",
    "start_threshold_dbfs",
    "stop_threshold_dbfs",
    "calibrated",
    "calibration_progress",
    "state",
    "is_speech",
    "speech_started",
    "speech_ended",
)


def finite_or_none(value: float | None) -> float | None:
    """Convert finite numeric values to floats and non-finite values to None."""
    if value is None:
        return None

    numeric_value = float(value)
    return numeric_value if math.isfinite(numeric_value) else None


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
    """Split mono audio into fixed-size blocks and zero-pad the last block."""
    signal = np.asarray(audio)

    if signal.ndim != 1:
        raise ValueError("Audio must be mono.")
    if signal.size == 0:
        raise ValueError("Audio must not be empty.")
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("Block size must be an integer.")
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
    session_offset_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one segment and collect one diagnostic record per audio block."""
    blocks = split_into_blocks(audio)
    trace: list[dict[str, Any]] = []

    active_blocks = 0
    speech_starts = 0
    speech_ends = 0
    state_transitions = 0
    previous_state: str | None = None

    for block_index, block in enumerate(blocks):
        metrics = monitor.analyze(block)
        result = detector.process(metrics)

        current_state = getattr(
            result.state,
            "value",
            str(result.state),
        )

        if result.is_speech:
            active_blocks += 1
        if result.speech_started:
            speech_starts += 1
        if result.speech_ended:
            speech_ends += 1
        if previous_state is not None and current_state != previous_state:
            state_transitions += 1

        segment_time = block_index * BLOCK_SIZE / SAMPLE_RATE
        trace.append(
            {
                "segment": name,
                "block_index": block_index,
                "segment_time_seconds": segment_time,
                "session_time_seconds": (
                    session_offset_seconds + segment_time
                ),
                "dbfs": finite_or_none(metrics.dbfs),
                "noise_floor_dbfs": finite_or_none(
                    detector.noise_floor_dbfs
                ),
                "start_threshold_dbfs": finite_or_none(
                    detector.start_threshold_dbfs
                ),
                "stop_threshold_dbfs": finite_or_none(
                    detector.stop_threshold_dbfs
                ),
                "calibrated": detector.is_calibrated,
                "calibration_progress": detector.calibration_progress,
                "state": current_state,
                "is_speech": bool(result.is_speech),
                "speech_started": bool(result.speech_started),
                "speech_ended": bool(result.speech_ended),
            }
        )
        previous_state = current_state

    processed_blocks = len(blocks)
    summary = {
        "name": name,
        "duration_seconds": len(audio) / SAMPLE_RATE,
        "processed_blocks": processed_blocks,
        "active_blocks": active_blocks,
        "active_ratio": active_blocks / processed_blocks,
        "speech_starts": speech_starts,
        "speech_ends": speech_ends,
        "state_transitions": state_transitions,
    }
    return summary, trace


def evaluate_session(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all calibration recordings with one persistent VAD instance."""
    monitor = AudioMonitor()
    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=1.0,
        noise_alpha=0.05,
        start_margin_db=12.0,
        stop_margin_db=6.0,
    )

    results: list[dict[str, Any]] = []
    full_trace: list[dict[str, Any]] = []
    session_offset = 0.0

    for name in SEGMENT_NAMES:
        path = input_dir / f"{name}.wav"
        if not path.exists():
            raise FileNotFoundError(f"Required recording not found: {path}")

        print(f"\nProcessing {name}...")
        audio = load_wav(path)
        summary, segment_trace = evaluate_segment(
            audio=audio,
            name=name,
            monitor=monitor,
            detector=detector,
            session_offset_seconds=session_offset,
        )
        results.append(summary)
        full_trace.extend(segment_trace)
        session_offset += summary["duration_seconds"]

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
        "false_activations_during_silence": silence_result["speech_starts"],
        "silence_active_blocks": silence_result["active_blocks"],
        "segments": results,
        "trace_records": len(full_trace),
    }
    return report, full_trace


def write_trace_csv(
    trace: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Write block-level VAD diagnostics to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        writer.writerows(trace)


def write_trace_plot(
    trace: list[dict[str, Any]],
    output_path: Path,
) -> bool:
    """Plot signal level, adaptive thresholds, and speech decisions if Matplotlib exists."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is not installed; skipping diagnostic plot.")
        return False

    times = np.asarray([row["session_time_seconds"] for row in trace])
    levels = np.asarray([
        np.nan if row["dbfs"] is None else row["dbfs"]
        for row in trace
    ])
    noise = np.asarray([
        np.nan if row["noise_floor_dbfs"] is None else row["noise_floor_dbfs"]
        for row in trace
    ])
    start = np.asarray([
        np.nan if row["start_threshold_dbfs"] is None
        else row["start_threshold_dbfs"]
        for row in trace
    ])
    stop = np.asarray([
        np.nan if row["stop_threshold_dbfs"] is None
        else row["stop_threshold_dbfs"]
        for row in trace
    ])
    active = np.asarray([row["is_speech"] for row in trace], dtype=bool)

    figure, axis = plt.subplots(figsize=(15, 7))
    axis.plot(times, levels, label="Block level (dBFS)", linewidth=0.8)
    axis.plot(times, noise, label="Estimated noise floor", linewidth=1.2)
    axis.plot(times, start, label="Start threshold", linestyle="--")
    axis.plot(times, stop, label="Stop threshold", linestyle=":")
    if np.any(active):
        axis.scatter(
            times[active],
            levels[active],
            label="Detected speech",
            s=10,
        )

    segment_names = []
    previous_segment = None
    for row in trace:
        if row["segment"] != previous_segment:
            segment_names.append((row["session_time_seconds"], row["segment"]))
            previous_segment = row["segment"]

    for position, (start_time, segment_name) in enumerate(segment_names):
        axis.axvline(start_time, linestyle="--", linewidth=0.7, alpha=0.5)
        axis.text(
            start_time,
            1.01,
            segment_name,
            transform=axis.get_xaxis_transform(),
            va="bottom",
            fontsize=9,
        )

    axis.set_title("CAEVRIS VAD diagnostic trace")
    axis.set_xlabel("Session time (seconds)")
    axis.set_ylabel("Level (dBFS)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return True


def print_report(report: dict[str, Any]) -> None:
    """Print a compact summary of the VAD evaluation."""
    print("\n" + "=" * 76)
    print("CAEVRIS VAD EVALUATION")
    print("=" * 76)
    print(
        f"{'Segment':<12}{'Blocks':>10}{'Active':>10}"
        f"{'Active %':>12}{'Starts':>10}{'Ends':>10}{'Transitions':>14}"
    )
    print("-" * 88)

    for segment in report["segments"]:
        print(
            f"{segment['name']:<12}"
            f"{segment['processed_blocks']:>10}"
            f"{segment['active_blocks']:>10}"
            f"{segment['active_ratio'] * 100:>11.2f}%"
            f"{segment['speech_starts']:>10}"
            f"{segment['speech_ends']:>10}"
            f"{segment['state_transitions']:>14}"
        )

    print("-" * 88)
    print("False activations during silence:", report["false_activations_during_silence"])
    print("Active blocks during silence:", report["silence_active_blocks"])
    print("Trace records:", report["trace_records"])
    print("=" * 88)


def main() -> None:
    """Parse command-line arguments and create JSON, CSV, and plot diagnostics."""
    parser = argparse.ArgumentParser(
        description="Evaluate and trace the CAEVRIS adaptive VAD."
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
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=Path("recordings/calibration/vad_trace.csv"),
        help="Path for the block-level CSV trace.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("recordings/calibration/vad_trace.png"),
        help="Path for the diagnostic plot.",
    )
    args = parser.parse_args()

    report, trace = evaluate_session(args.input)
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
    write_trace_csv(trace, args.trace_csv)
    plot_created = write_trace_plot(trace, args.plot)

    print(f"\nJSON report saved to: {args.output}")
    print(f"CSV trace saved to: {args.trace_csv}")
    if plot_created:
        print(f"Diagnostic plot saved to: {args.plot}")


if __name__ == "__main__":
    main()

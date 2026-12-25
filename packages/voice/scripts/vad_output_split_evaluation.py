"""Evaluate frame-level speech activity and segment endpointing for CAEVRIS.

Run from packages/voice:
    uv run python scripts/vad_output_split_evaluation.py

The script writes a JSON summary and a per-frame CSV trace. It uses the
existing silence recording for calibration and evaluates the normal,
whisper, and distance recordings independently.
"""

import argparse
import csv
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np

from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector
from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureExtractor


SAMPLE_RATE = 16000
HOP_LENGTH_MS = 10.0
RECORDING_NAMES = ("silence", "normal", "whisper", "distance")


def load_pcm16_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an uncompressed PCM16 WAV file and return normalized mono audio."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        actual_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        frame_count = wav_file.getnframes()
        raw = wav_file.readframes(frame_count)

    if compression != "NONE" or sample_width != 2:
        raise ValueError(f"{path.name}: expected uncompressed 16-bit PCM WAV.")
    if actual_rate != sample_rate:
        raise ValueError(
            f"{path.name}: expected {sample_rate} Hz, received {actual_rate} Hz."
        )
    if channels not in (1, 2):
        raise ValueError(f"{path.name}: expected mono or stereo audio.")

    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)
    if audio.size == 0:
        raise ValueError(f"{path.name}: recording is empty.")
    return audio


def summarize_diagnostics(diagnostics: list[Any], hop_length_ms: float) -> dict:
    """Summarize candidate, confirmed-frame, segment, and endpointing outputs."""
    if not diagnostics:
        raise ValueError("Cannot summarize an empty diagnostic sequence.")

    frame_count = len(diagnostics)
    speech_candidates = sum(item.speech_candidate for item in diagnostics)
    speech_active = sum(item.speech_active for item in diagnostics)
    segment_active = sum(item.speech_segment_active for item in diagnostics)
    endpointing = sum(item.speech_endpointing for item in diagnostics)
    starts = sum(item.speech_started for item in diagnostics)
    ends = sum(item.speech_ended for item in diagnostics)

    return {
        "frames": frame_count,
        "duration_seconds": frame_count * hop_length_ms / 1000.0,
        "speech_candidate_frames": int(speech_candidates),
        "speech_candidate_ratio": speech_candidates / frame_count,
        "speech_active_frames": int(speech_active),
        "speech_active_ratio": speech_active / frame_count,
        "speech_segment_active_frames": int(segment_active),
        "speech_segment_active_ratio": segment_active / frame_count,
        "speech_endpointing_frames": int(endpointing),
        "speech_endpointing_ratio": endpointing / frame_count,
        "speech_started_events": int(starts),
        "speech_ended_events": int(ends),
        "final_state": diagnostics[-1].state.value,
    }


def write_trace(
    output_path: Path,
    traces: list[dict[str, Any]],
) -> None:
    """Write all per-frame diagnostic fields to a CSV file."""
    if not traces:
        raise ValueError("Cannot write an empty VAD trace.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(traces[0])
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(traces)


def evaluate_recording(
    name: str,
    audio: np.ndarray,
    calibration_features: Any,
    extractor: FeatureExtractor,
) -> tuple[dict, list[dict[str, Any]]]:
    """Evaluate one recording with a fresh detector calibrated on silence."""
    detector = FeatureBasedActivityDetector(hop_length_ms=HOP_LENGTH_MS)
    calibration = detector.calibrate(calibration_features)

    acoustic_features = compute_acoustic_features(extractor.extract(audio))
    diagnostics = detector.process_with_diagnostics(acoustic_features)
    summary = summarize_diagnostics(diagnostics, HOP_LENGTH_MS)

    summary["calibration"] = {
        "noise_floor_dbfs": calibration.noise_floor_dbfs,
        "noise_zcr_p95": calibration.noise_zcr_p95,
        "start_threshold_dbfs": calibration.start_threshold_dbfs,
        "stop_threshold_dbfs": calibration.stop_threshold_dbfs,
        "whisper_threshold_dbfs": calibration.whisper_threshold_dbfs,
    }

    trace_rows = []
    for frame_index, item in enumerate(diagnostics):
        trace_rows.append(
            {
                "recording": name,
                "frame_index": frame_index,
                "time_seconds": frame_index * HOP_LENGTH_MS / 1000.0,
                "rms_dbfs": item.rms_dbfs,
                "zcr": item.zcr,
                "energy_candidate": item.energy_candidate,
                "whisper_candidate": item.whisper_candidate,
                "speech_candidate": item.speech_candidate,
                "hold_candidate": item.hold_candidate,
                "speech_active": item.speech_active,
                "speech_segment_active": item.speech_segment_active,
                "speech_endpointing": item.speech_endpointing,
                "state": item.state.value,
                "speech_started": item.speech_started,
                "speech_ended": item.speech_ended,
            }
        )

    return summary, trace_rows


def main() -> None:
    """Parse command-line arguments and evaluate the calibration recordings."""
    parser = argparse.ArgumentParser(
        description="Evaluate the separated CAEVRIS VAD output signals."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("recordings/calibration"),
        help="Directory containing the four calibration WAV recordings.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/calibration/vad_output_split_report.json"),
        help="Path for the JSON summary report.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("recordings/calibration/vad_output_split_trace.csv"),
        help="Path for the per-frame CSV trace.",
    )
    args = parser.parse_args()

    paths = {name: args.input_dir / f"{name}.wav" for name in RECORDING_NAMES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit("Missing required recordings:\n" + "\n".join(missing))

    audio = {name: load_pcm16_mono(path) for name, path in paths.items()}
    extractor = FeatureExtractor()
    calibration_features = compute_acoustic_features(
        extractor.extract(audio["silence"])
    )

    report = {
        "sample_rate": SAMPLE_RATE,
        "feature_hop_ms": HOP_LENGTH_MS,
        "calibration_recording": paths["silence"].name,
        "outputs": {
            "speech_candidate": "Raw acoustic onset decision for the current frame.",
            "speech_active": (
                "Confirmed frame-level speech activity; false during endpointing."
            ),
            "speech_segment_active": (
                "Speech segment lifecycle flag, including the endpointing hangover."
            ),
            "speech_endpointing": (
                "True while waiting for the configured silence duration to end a segment."
            ),
        },
        "recordings": {},
    }
    all_traces = []

    for name in RECORDING_NAMES:
        summary, traces = evaluate_recording(
            name=name,
            audio=audio[name],
            calibration_features=calibration_features,
            extractor=extractor,
        )
        report["recordings"][name] = summary
        all_traces.extend(traces)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    write_trace(args.trace, all_traces)

    print("\nCAEVRIS VAD OUTPUT SPLIT EVALUATION")
    print("=" * 96)
    print(
        f"{'Recording':<12}{'Candidate':>12}{'Frame active':>15}"
        f"{'Segment active':>17}{'Endpointing':>14}{'Starts':>9}{'Ends':>8}"
    )
    print("-" * 96)
    for name, result in report["recordings"].items():
        print(
            f"{name:<12}"
            f"{result['speech_candidate_ratio'] * 100:>11.2f}%"
            f"{result['speech_active_ratio'] *  100:>14.2f}%"
            f"{result['speech_segment_active_ratio'] * 100:>16.2f}%"
            f"{result['speech_endpointing_ratio'] * 100:>13.2f}%"
            f"{result['speech_started_events']:>9}"
            f"{result['speech_ended_events']:>8}"
        )
    print("=" * 96)
    print(f"JSON report: {args.output}")
    print(f"CSV trace:   {args.trace}")


if __name__ == "__main__":
    main()

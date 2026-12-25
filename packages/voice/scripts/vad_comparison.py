"""Compare the legacy adaptive VAD with the feature-based CAEVRIS VAD."""

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np

from caevris_voice.audio.activity import ActivityResult
from caevris_voice.audio.adaptive_activity import AdaptiveAudioActivityDetector
from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector
from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureExtractor
from caevris_voice.audio.monitor import AudioMonitor


def load_pcm16_mono(path: Path, sample_rate: int) -> np.ndarray:
    """Load a mono or stereo 16-bit PCM WAV file as normalized mono audio."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        actual_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        raw = wav_file.readframes(wav_file.getnframes())

    if compression != "NONE" or sample_width != 2:
        raise ValueError(f"{path.name}: expected uncompressed 16-bit PCM WAV.")
    if actual_rate != sample_rate:
        raise ValueError(
            f"{path.name}: expected {sample_rate} Hz, received {actual_rate} Hz."
        )
    if channels not in (1, 2):
        raise ValueError(f"{path.name}: expected one or two audio channels.")

    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)
    if audio.size == 0:
        raise ValueError(f"{path.name}: recording is empty.")
    return audio


def split_blocks(audio: np.ndarray, block_size: int) -> list[np.ndarray]:
    """Split audio into fixed-size blocks and zero-pad the final block."""
    blocks = []
    for start in range(0, audio.size, block_size):
        block = audio[start : start + block_size]
        if block.size < block_size:
            block = np.pad(block, (0, block_size - block.size))
        blocks.append(block)
    return blocks


def summarize_results(results: list[ActivityResult]) -> dict:
    """Summarize activity ratio, transitions, and active-state durations."""
    if not results:
        raise ValueError("Cannot summarize an empty result sequence.")

    active_count = sum(result.is_speech for result in results)
    starts = sum(result.speech_started for result in results)
    ends = sum(result.speech_ended for result in results)
    states = [result.state.value for result in results]
    transitions = sum(
        previous != current
        for previous, current in zip(states, states[1:])
    )
    return {
        "frames_or_blocks": len(results),
        "active_frames_or_blocks": int(active_count),
        "active_ratio": float(active_count / len(results)),
        "speech_starts": int(starts),
        "speech_ends": int(ends),
        "state_transitions": int(transitions),
        "final_state": states[-1],
    }


def summarize_release(
    results: list[ActivityResult],
    frame_duration_seconds: float,
) -> dict:
    """Measure when the detector returns to IDLE during a trailing-silence phase."""
    if not results:
        raise ValueError("Cannot summarize an empty trailing-silence sequence.")
    if not np.isfinite(frame_duration_seconds) or frame_duration_seconds <= 0:
        raise ValueError("Frame duration must be positive and finite.")

    end_indices = [index for index, result in enumerate(results) if result.speech_ended]
    return {
        "frames": len(results),
        "duration_seconds": len(results) * frame_duration_seconds,
        "initial_state": results[0].state.value,
        "returned_to_idle": results[-1].state.value == "idle",
        "speech_ended": bool(end_indices),
        "release_frame_index": end_indices[0] if end_indices else None,
        "release_latency_seconds": (
            (end_indices[0] + 1) * frame_duration_seconds if end_indices else None
        ),
        "final_state": results[-1].state.value,
        "active_frames": int(sum(result.is_speech for result in results)),
    }


def evaluate_legacy(
    audio: np.ndarray,
    calibration_audio: np.ndarray,
    sample_rate: int,
    block_size: int,
    tail_silence_seconds: float = 0.7,
) -> tuple[dict, dict]:
    """Evaluate the legacy VAD separately on recording and trailing silence."""
    monitor = AudioMonitor()
    detector = AdaptiveAudioActivityDetector(
        sample_rate=sample_rate,
        calibration_duration=1.0,
    )

    calibration_blocks = split_blocks(calibration_audio, block_size)
    required_calibration_blocks = int(sample_rate / block_size)
    for block in calibration_blocks[:required_calibration_blocks]:
        detector.process(monitor.analyze(block))

    if not detector.is_calibrated:
        raise RuntimeError("Legacy VAD did not complete its one-second calibration.")

    original_results = [
        detector.process(monitor.analyze(block))
        for block in split_blocks(audio, block_size)
    ]
    tail_audio = np.zeros(
        int(round(sample_rate * tail_silence_seconds)),
        dtype=np.float32,
    )
    tail_results = [
        detector.process(monitor.analyze(block))
        for block in split_blocks(tail_audio, block_size)
    ]
    return (
        summarize_results(original_results),
        summarize_release(tail_results, block_size / sample_rate),
    )

def evaluate_feature_based(
    audio: np.ndarray,
    calibration_audio: np.ndarray,
    extractor: FeatureExtractor,
    hop_length_ms: float,
    segment_name: str,
    tail_silence_seconds: float = 0.7,
) -> tuple[dict, dict, list[dict]]:
    """Evaluate original audio and trailing silence with continuous VAD state."""
    calibration_features = compute_acoustic_features(
        extractor.extract(calibration_audio)
    )
    detector = FeatureBasedActivityDetector(hop_length_ms=hop_length_ms)
    detector.calibrate(calibration_features)

    recording_features = compute_acoustic_features(extractor.extract(audio))
    original_diagnostics = detector.process_with_diagnostics(recording_features)
    original_results = [
        ActivityResult(
            state=item.state,
            is_speech=item.is_speech,
            speech_started=item.speech_started,
            speech_ended=item.speech_ended,
        )
        for item in original_diagnostics
    ]
    summary = summarize_results(original_results)
    summary["calibration_noise_floor_dbfs"] = detector.calibration.noise_floor_dbfs
    summary["calibration_noise_zcr_p95"] = detector.calibration.noise_zcr_p95
    summary["start_threshold_dbfs"] = detector.calibration.start_threshold_dbfs
    summary["stop_threshold_dbfs"] = detector.calibration.stop_threshold_dbfs
    summary["whisper_threshold_dbfs"] = detector.calibration.whisper_threshold_dbfs

    energy_only = sum(item.energy_candidate and not item.whisper_candidate
                      for item in original_diagnostics)
    whisper_only = sum(item.whisper_candidate and not item.energy_candidate
                       for item in original_diagnostics)
    both = sum(item.energy_candidate and item.whisper_candidate
               for item in original_diagnostics)
    neither = sum(not item.candidate for item in original_diagnostics)
    summary["decision_path_counts"] = {
        "energy_only": int(energy_only),
        "whisper_only": int(whisper_only),
        "both": int(both),
        "neither": int(neither),
        "energy_triggered": int(energy_only + both),
        "whisper_triggered": int(whisper_only + both),
    }

    tail_audio = np.zeros(
        int(round(extractor.config.sample_rate * tail_silence_seconds)),
        dtype=np.float32,
    )
    tail_features = compute_acoustic_features(extractor.extract(tail_audio))
    tail_diagnostics = detector.process_with_diagnostics(tail_features)
    tail_results = [
        ActivityResult(
            state=item.state,
            is_speech=item.is_speech,
            speech_started=item.speech_started,
            speech_ended=item.speech_ended,
        )
        for item in tail_diagnostics
    ]
    tail_summary = summarize_release(tail_results, hop_length_ms / 1000.0)

    trace_rows = []
    phases = (
        ("recording", original_diagnostics, 0.0),
        ("trailing_silence", tail_diagnostics, audio.size / extractor.config.sample_rate),
    )
    for phase, phase_diagnostics, time_offset in phases:
        for frame_index, item in enumerate(phase_diagnostics):
            trace_rows.append(
                {
                    "segment": segment_name,
                    "phase": phase,
                    "frame_index": frame_index,
                    "segment_time_seconds": frame_index * hop_length_ms / 1000.0,
                    "session_time_seconds": time_offset + frame_index * hop_length_ms / 1000.0,
                    "rms_dbfs": item.rms_dbfs,
                    "zcr": item.zcr,
                    "start_threshold_dbfs": detector.calibration.start_threshold_dbfs,
                    "stop_threshold_dbfs": detector.calibration.stop_threshold_dbfs,
                    "whisper_threshold_dbfs": detector.calibration.whisper_threshold_dbfs,
                    "energy_candidate": item.energy_candidate,
                    "whisper_candidate": item.whisper_candidate,
                    "candidate": item.candidate,
                    "hold_candidate": item.hold_candidate,
                    "state": item.state.value,
                    "is_speech": item.is_speech,
                    "speech_started": item.speech_started,
                    "speech_ended": item.speech_ended,
                }
            )
    return summary, tail_summary, trace_rows


def write_trace_csv(rows: list[dict], output_path: Path) -> None:
    """Write frame-level VAD diagnostics to a CSV file."""
    if not rows:
        raise ValueError("Cannot write an empty VAD trace.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run both VAD implementations against the calibration recording set."""
    parser = argparse.ArgumentParser(
        description="Compare legacy and feature-based CAEVRIS VAD implementations."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("recordings/calibration"),
        help="Directory containing silence.wav, normal.wav, whisper.wav and distance.wav.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/calibration/vad_comparison.json"),
        help="Path of the JSON comparison report.",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=Path("recordings/calibration/vad_feature_trace.csv"),
        help="Path of the frame-level feature VAD CSV trace.",
    )
    parser.add_argument(
        "--tail-silence",
        type=float,
        default=0.7,
        help="Seconds of digital silence appended after each recording for release evaluation.",
    )
    args = parser.parse_args()

    sample_rate = 16000
    block_size = 320
    hop_length_ms = 10.0

    silence_path = args.input_dir / "silence.wav"
    if not silence_path.is_file():
        raise SystemExit(f"Missing calibration recording: {silence_path}")

    calibration_audio = load_pcm16_mono(silence_path, sample_rate)
    if calibration_audio.size < sample_rate:
        raise SystemExit("The silence recording must contain at least one second.")

    extractor = FeatureExtractor()
    recordings = {
        "silence": silence_path,
        "normal": args.input_dir / "normal.wav",
        "whisper": args.input_dir / "whisper.wav",
        "distance": args.input_dir / "distance.wav",
    }

    if not np.isfinite(args.tail_silence) or args.tail_silence <= 0:
        raise SystemExit("--tail-silence must be a positive finite number.")

    report = {
        "sample_rate": sample_rate,
        "legacy_block_size": block_size,
        "feature_hop_ms": hop_length_ms,
        "tail_silence_seconds": args.tail_silence,
        "calibration_file": silence_path.name,
        "results": {},
    }

    all_trace_rows: list[dict] = []
    for label, path in recordings.items():
        if not path.is_file():
            raise SystemExit(f"Missing recording for '{label}': {path}")

        audio = load_pcm16_mono(path, sample_rate)
        feature_summary, feature_tail, trace_rows = evaluate_feature_based(
            audio,
            calibration_audio,
            extractor,
            hop_length_ms,
            label,
            args.tail_silence,
        )
        legacy_summary, legacy_tail = evaluate_legacy(
            audio,
            calibration_audio,
            sample_rate,
            block_size,
            args.tail_silence,
        )
        all_trace_rows.extend(trace_rows)
        report["results"][label] = {
            "legacy_adaptive_vad": {
                "recording": legacy_summary,
                "trailing_silence": legacy_tail,
            },
            "feature_based_vad": {
                "recording": feature_summary,
                "trailing_silence": feature_tail,
            },
        }

    write_trace_csv(all_trace_rows, args.trace_output)
    report["feature_trace_csv"] = str(args.trace_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Comparison report saved to: {args.output}")
    print(f"Feature trace saved to: {args.trace_output}")
    for label, values in report["results"].items():
        print(f"\n{label.upper()}")
        for detector_name, phases in values.items():
            recording_metrics = phases["recording"]
            tail_metrics = phases["trailing_silence"]
            print(
                f"  {detector_name:24s} "
                f"active={recording_metrics['active_ratio'] * 100:6.2f}% "
                f"starts={recording_metrics['speech_starts']:2d} "
                f"ends={recording_metrics['speech_ends']:2d} "
                f"tail_final={tail_metrics['final_state']:8s} "
                f"release={tail_metrics['release_latency_seconds']}"
            )


if __name__ == "__main__":
    main()

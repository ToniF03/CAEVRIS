"""Compare baseline and temporally smoothed CAEVRIS feature-based VAD."""

import argparse
import csv
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np

from caevris_voice.audio.activity import ActivityResult
from caevris_voice.audio.adaptive_activity import AdaptiveAudioActivityDetector
from caevris_voice.audio.feature_activity import FeatureBasedActivityDetector
from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureExtractor
from caevris_voice.audio.monitor import AudioMonitor
from caevris_voice.audio.temporal_smoothing import TemporalSmoother

SAMPLE_RATE = 16000
LEGACY_BLOCK_SIZE = 320
FEATURE_HOP_MS = 10.0
SEGMENT_NAMES = ("silence", "normal", "whisper", "distance")


def load_pcm16_mono(path: Path, sample_rate: int) -> np.ndarray:
    """Load an uncompressed 16-bit PCM WAV file and convert it to mono float32."""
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
    """Split mono audio into fixed-size blocks and zero-pad the final block."""
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a non-empty mono signal.")
    if block_size <= 0:
        raise ValueError("Block size must be positive.")

    blocks: list[np.ndarray] = []
    for start in range(0, audio.size, block_size):
        block = audio[start : start + block_size]
        if block.size < block_size:
            block = np.pad(block, (0, block_size - block.size))
        blocks.append(block)
    return blocks


def summarize_results(
    results: list[ActivityResult],
    frame_duration: float,
    raw_candidates: list[bool] | None = None,
) -> dict[str, Any]:
    """Summarize activity, state changes, and candidate-to-detection latency."""
    if not results:
        raise ValueError("Cannot summarize an empty result sequence.")

    states = [result.state.value for result in results]
    active_count = sum(result.is_speech for result in results)
    start_indices = [i for i, result in enumerate(results) if result.speech_started]
    end_indices = [i for i, result in enumerate(results) if result.speech_ended]
    transitions = sum(a != b for a, b in zip(states, states[1:]))
    first_candidate = (
        next((i for i, value in enumerate(raw_candidates) if value), None)
        if raw_candidates is not None
        else None
    )
    first_start = start_indices[0] if start_indices else None
    candidate_to_start = (
        (first_start - first_candidate) * frame_duration
        if first_candidate is not None and first_start is not None
        else None
    )
    return {
        "frames_or_blocks": len(results),
        "duration_seconds": len(results) * frame_duration,
        "active_frames_or_blocks": int(active_count),
        "active_ratio": float(active_count / len(results)),
        "speech_starts": len(start_indices),
        "speech_ends": len(end_indices),
        "state_transitions": int(transitions),
        "first_speech_start_frame": start_indices[0] if start_indices else None,
        "first_speech_start_seconds": (
            (start_indices[0] + 1) * frame_duration if start_indices else None
        ),
        "first_raw_candidate_frame": first_candidate,
        "candidate_to_speech_start_latency_seconds": candidate_to_start,
        "final_state": states[-1],
    }


def summarize_release(results: list[ActivityResult], frame_duration: float) -> dict[str, Any]:
    """Measure release behavior while processing the appended silence tail."""
    if not results:
        raise ValueError("Cannot summarize an empty trailing-silence sequence.")
    end_indices = [i for i, result in enumerate(results) if result.speech_ended]
    return {
        "frames": len(results),
        "duration_seconds": len(results) * frame_duration,
        "initial_state": results[0].state.value,
        "returned_to_idle": results[-1].state.value == "idle",
        "speech_ended": bool(end_indices),
        "release_frame_index": end_indices[0] if end_indices else None,
        "release_latency_seconds": (
            (end_indices[0] + 1) * frame_duration if end_indices else None
        ),
        "final_state": results[-1].state.value,
        "active_frames": int(sum(result.is_speech for result in results)),
    }


def make_feature_detector(hop_length_ms: float) -> FeatureBasedActivityDetector:
    """Create the unchanged feature VAD used by both comparison variants."""
    return FeatureBasedActivityDetector(hop_length_ms=hop_length_ms)


def evaluate_feature_variant(
    audio: np.ndarray,
    calibration_audio: np.ndarray,
    extractor: FeatureExtractor,
    segment_name: str,
    variant_name: str,
    smooth_start: bool,
    smooth_hold: bool,
    window_size: int,
    activation_ratio: float,
    release_ratio: float,
    tail_silence_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate baseline or smoothed VAD using identical raw acoustic features.

    The smoother is applied externally to the detector's onset and hold
    candidates. The feature detector itself is not modified. Separate
    smoothers preserve the detector's existing distinction between the
    stricter speech-onset condition and the more permissive speech-hold
    condition.
    """
    detector = make_feature_detector(FEATURE_HOP_MS)
    calibration_features = compute_acoustic_features(extractor.extract(calibration_audio))
    calibration = detector.calibrate(calibration_features)

    start_smoother = TemporalSmoother(
        window_size=window_size,
        activation_ratio=activation_ratio,
        release_ratio=release_ratio,
    )
    hold_smoother = TemporalSmoother(
        window_size=window_size,
        activation_ratio=activation_ratio,
        release_ratio=release_ratio,
    )

    trace_rows: list[dict[str, Any]] = []
    phase_results: dict[str, list[ActivityResult]] = {}
    phase_raw_candidates: dict[str, list[bool]] = {}
    phase_smoothed_candidates: dict[str, list[bool]] = {}
    phase_inputs = (
        ("recording", audio),
        (
            "trailing_silence",
            np.zeros(int(round(SAMPLE_RATE * tail_silence_seconds)), dtype=np.float32),
        ),
    )

    for phase, phase_audio in phase_inputs:
        acoustic = compute_acoustic_features(extractor.extract(phase_audio))
        rms = np.asarray(acoustic.rms, dtype=np.float64)
        zcr = np.asarray(acoustic.zero_crossing_rate, dtype=np.float64)
        results: list[ActivityResult] = []
        raw_candidates: list[bool] = []
        smoothed_candidates: list[bool] = []

        for frame_index, (frame_rms, frame_zcr) in enumerate(zip(rms, zcr, strict=True)):
            level_dbfs = 20.0 * np.log10(max(float(frame_rms), 1e-12))
            energy_candidate = bool(level_dbfs >= calibration.start_threshold_dbfs)
            whisper_candidate = bool(
                level_dbfs >= calibration.whisper_threshold_dbfs
                and frame_zcr >= calibration.noise_zcr_p95 + detector.zcr_margin
            )
            raw_candidate = bool(energy_candidate or whisper_candidate)
            raw_hold_candidate = bool(level_dbfs >= calibration.stop_threshold_dbfs)

            start_vote = start_smoother.process(raw_candidate) if smooth_start else None
            hold_vote = hold_smoother.process(raw_hold_candidate) if smooth_hold else None
            start_candidate = (
                start_vote.smoothed_candidate if start_vote is not None else raw_candidate
            )
            hold_candidate = (
                hold_vote.smoothed_candidate
                if hold_vote is not None
                else raw_hold_candidate
            )

            # _advance_state is the existing state-machine transition function;
            # only its two boolean inputs are replaced by smoothed decisions.
            result = detector._advance_state(start_candidate, hold_candidate)
            results.append(result)
            raw_candidates.append(raw_candidate)
            smoothed_candidates.append(start_candidate)

            trace_rows.append(
                {
                    "segment": segment_name,
                    "variant": variant_name,
                    "phase": phase,
                    "frame_index": frame_index,
                    "segment_time_seconds": frame_index * FEATURE_HOP_MS / 1000.0,
                    "rms_dbfs": float(level_dbfs),
                    "zcr": float(frame_zcr),
                    "noise_floor_dbfs": calibration.noise_floor_dbfs,
                    "start_threshold_dbfs": calibration.start_threshold_dbfs,
                    "stop_threshold_dbfs": calibration.stop_threshold_dbfs,
                    "whisper_threshold_dbfs": calibration.whisper_threshold_dbfs,
                    "energy_candidate": energy_candidate,
                    "whisper_candidate": whisper_candidate,
                    "raw_candidate": raw_candidate,
                    "raw_hold_candidate": raw_hold_candidate,
                    "smoothed_candidate": start_candidate,
                    "smoothed_hold_candidate": hold_candidate,
                    "start_positive_votes": (
                        start_vote.positive_frames if start_vote is not None else None
                    ),
                    "start_negative_votes": (
                        start_vote.negative_frames if start_vote is not None else None
                    ),
                    "hold_positive_votes": (
                        hold_vote.positive_frames if hold_vote is not None else None
                    ),
                    "hold_negative_votes": (
                        hold_vote.negative_frames if hold_vote is not None else None
                    ),
                    "state": result.state.value,
                    "is_speech": result.is_speech,
                    "speech_started": result.speech_started,
                    "speech_ended": result.speech_ended,
                }
            )

        phase_results[phase] = results
        phase_raw_candidates[phase] = raw_candidates
        phase_smoothed_candidates[phase] = smoothed_candidates

    recording_summary = summarize_results(
        phase_results["recording"],
        FEATURE_HOP_MS / 1000.0,
        phase_raw_candidates["recording"],
    )
    smoothed_first = next(
        (i for i, value in enumerate(phase_smoothed_candidates["recording"]) if value),
        None,
    )
    smoothed_start_indices = [
        i for i, result in enumerate(phase_results["recording"]) if result.speech_started
    ]
    recording_summary["first_smoothed_candidate_frame"] = smoothed_first
    recording_summary["smoothed_candidate_to_speech_start_latency_seconds"] = (
        (smoothed_start_indices[0] - smoothed_first) * FEATURE_HOP_MS / 1000.0
        if smoothed_first is not None and smoothed_start_indices
        else None
    )

    tail_summary = summarize_release(
        phase_results["trailing_silence"], FEATURE_HOP_MS / 1000.0
    )
    recording_summary.update(
        {
            "calibration_noise_floor_dbfs": calibration.noise_floor_dbfs,
            "calibration_noise_zcr_p95": calibration.noise_zcr_p95,
            "start_threshold_dbfs": calibration.start_threshold_dbfs,
            "stop_threshold_dbfs": calibration.stop_threshold_dbfs,
            "whisper_threshold_dbfs": calibration.whisper_threshold_dbfs,
            "smoothing_enabled": smooth_start or smooth_hold,
            "smoothing_window_frames": window_size if smooth_start or smooth_hold else 1,
            "smoothing_activation_ratio": activation_ratio if smooth_start or smooth_hold else 1.0,
            "smoothing_release_ratio": release_ratio if smooth_start or smooth_hold else 1.0,
            "smoothing_applied_to": [
                name
                for name, enabled in (
                    ("start_candidate", smooth_start),
                    ("hold_candidate", smooth_hold),
                )
                if enabled
            ],
        }
    )
    return recording_summary, tail_summary, trace_rows


def evaluate_legacy(
    audio: np.ndarray,
    calibration_audio: np.ndarray,
    tail_silence_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate the existing block-based adaptive VAD for reference."""
    monitor = AudioMonitor()
    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=1.0,
    )
    calibration_blocks = split_blocks(calibration_audio, LEGACY_BLOCK_SIZE)
    for block in calibration_blocks[: SAMPLE_RATE // LEGACY_BLOCK_SIZE]:
        detector.process(monitor.analyze(block))
    if not detector.is_calibrated:
        raise RuntimeError("Legacy VAD did not complete its one-second calibration.")

    recording_results = [
        detector.process(monitor.analyze(block))
        for block in split_blocks(audio, LEGACY_BLOCK_SIZE)
    ]
    tail_audio = np.zeros(int(round(SAMPLE_RATE * tail_silence_seconds)), dtype=np.float32)
    tail_results = [
        detector.process(monitor.analyze(block))
        for block in split_blocks(tail_audio, LEGACY_BLOCK_SIZE)
    ]
    return (
        summarize_results(recording_results, LEGACY_BLOCK_SIZE / SAMPLE_RATE),
        summarize_release(tail_results, LEGACY_BLOCK_SIZE / SAMPLE_RATE),
    )


def write_trace_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write frame-level diagnostics for every segment and detector variant."""
    if not rows:
        raise ValueError("Cannot write an empty VAD trace.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the four-way candidate-path ablation over several window sizes."""
    parser = argparse.ArgumentParser(
        description="Ablate temporal smoothing on CAEVRIS feature-VAD candidate paths."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("recordings/calibration"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("recordings/calibration/vad_ablation.json"),
    )
    parser.add_argument(
        "--trace-output", type=Path,
        default=Path("recordings/calibration/vad_ablation_trace.csv"),
    )
    parser.add_argument("--tail-silence", type=float, default=0.7)
    parser.add_argument("--windows", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--activation-ratio", type=float, default=0.6)
    parser.add_argument("--release-ratio", type=float, default=0.6)
    args = parser.parse_args()

    if not np.isfinite(args.tail_silence) or args.tail_silence <= 0:
        raise SystemExit("--tail-silence must be positive and finite.")
    if not args.windows or any(
        isinstance(size, bool) or size <= 0 for size in args.windows
    ):
        raise SystemExit("--windows must contain positive integers.")
    if len(set(args.windows)) != len(args.windows):
        raise SystemExit("--windows must not contain duplicates.")
    if not 0 < args.activation_ratio <= 1 or not 0 < args.release_ratio <= 1:
        raise SystemExit("Vote ratios must be in the interval (0, 1].")

    input_dir = args.input_dir
    calibration_path = input_dir / "silence.wav"
    if not calibration_path.is_file():
        raise SystemExit(f"Missing calibration recording: {calibration_path}")
    calibration_audio = load_pcm16_mono(calibration_path, SAMPLE_RATE)
    if calibration_audio.size < SAMPLE_RATE:
        raise SystemExit("The silence recording must contain at least one second.")

    # The first configuration is the unmodified feature-VAD reference.
    configurations: list[tuple[str, bool, bool, int]] = [
        ("feature_baseline", False, False, 1)
    ]
    for window_size in args.windows:
        configurations.extend(
            [
                (f"start_only_w{window_size}", True, False, window_size),
                (f"hold_only_w{window_size}", False, True, window_size),
                (f"both_paths_w{window_size}", True, True, window_size),
            ]
        )

    extractor = FeatureExtractor()
    report: dict[str, Any] = {
        "sample_rate": SAMPLE_RATE,
        "legacy_block_size": LEGACY_BLOCK_SIZE,
        "feature_hop_ms": FEATURE_HOP_MS,
        "tail_silence_seconds": args.tail_silence,
        "calibration_file": calibration_path.name,
        "experiment": "candidate_path_ablation",
        "smoothing_configuration": {
            "window_sizes": args.windows,
            "activation_ratio": args.activation_ratio,
            "release_ratio": args.release_ratio,
            "variants": [
                {
                    "name": name,
                    "smooth_start_candidate": smooth_start,
                    "smooth_hold_candidate": smooth_hold,
                    "window_size": window_size,
                }
                for name, smooth_start, smooth_hold, window_size in configurations
            ],
        },
        "results": {},
    }
    all_trace_rows: list[dict[str, Any]] = []

    for segment_name in SEGMENT_NAMES:
        path = input_dir / f"{segment_name}.wav"
        if not path.is_file():
            raise SystemExit(f"Missing recording for '{segment_name}': {path}")
        audio = load_pcm16_mono(path, SAMPLE_RATE)
        segment_result: dict[str, Any] = {}

        for variant_name, smooth_start, smooth_hold, window_size in configurations:
            recording, tail, rows = evaluate_feature_variant(
                audio=audio,
                calibration_audio=calibration_audio,
                extractor=extractor,
                segment_name=segment_name,
                variant_name=variant_name,
                smooth_start=smooth_start,
                smooth_hold=smooth_hold,
                window_size=window_size,
                activation_ratio=args.activation_ratio,
                release_ratio=args.release_ratio,
                tail_silence_seconds=args.tail_silence,
            )
            segment_result[variant_name] = {
                "recording": recording,
                "trailing_silence": tail,
            }
            all_trace_rows.extend(rows)

        legacy_recording, legacy_tail = evaluate_legacy(
            audio, calibration_audio, args.tail_silence
        )
        segment_result["legacy_adaptive_vad"] = {
            "recording": legacy_recording,
            "trailing_silence": legacy_tail,
        }
        report["results"][segment_name] = segment_result

    write_trace_csv(all_trace_rows, args.trace_output)
    report["trace_csv"] = str(args.trace_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"JSON report: {args.output}")
    print(f"CSV trace:   {args.trace_output}")
    for segment_name, variants in report["results"].items():
        print(f"\\n{segment_name.upper()}")
        for variant_name, variant_result in variants.items():
            recording = variant_result["recording"]
            tail = variant_result["trailing_silence"]
            print(
                f"  {variant_name:22s} active={recording['active_ratio']:.1%} "
                f"starts={recording['speech_starts']} ends={recording['speech_ends']} "
                f"transitions={recording['state_transitions']} "
                f"release={tail['release_latency_seconds']}s "
                f"final={tail['final_state']}"
            )


if __name__ == "__main__":
    main()

"""Prepare, validate, and evaluate manually annotated CAEVRIS VAD datasets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import wave
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_HOP_MS = 10.0


def read_wav_metadata(path: Path) -> dict[str, Any]:
    """Read basic WAV metadata without loading the audio samples."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        frames = wav_file.getnframes()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
    return {
        "file": path.name,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "compression": compression,
        "frame_count": frames,
        "duration_seconds": frames / sample_rate if sample_rate else 0.0,
    }


def prepare_dataset(audio_dir: Path, output_path: Path) -> dict[str, Any]:
    """Create an annotation template containing every WAV file in a directory."""
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory does not exist: {audio_dir}")

    recordings: list[dict[str, Any]] = []
    for wav_path in sorted(audio_dir.glob("*.wav")):
        metadata = read_wav_metadata(wav_path)
        if metadata["compression"] != "NONE":
            raise ValueError(f"Unsupported WAV compression in {wav_path.name}.")
        if metadata["sample_width_bytes"] not in (2, 3, 4):
            raise ValueError(f"Unsupported PCM sample width in {wav_path.name}.")
        recordings.append(
            {
                "recording_id": wav_path.stem,
                "trace_segment": wav_path.stem,
                **metadata,
                "conditions": [],
                "notes": "",
                "speech_segments": [],
            }
        )

    if not recordings:
        raise ValueError(f"No WAV files found in {audio_dir}.")

    dataset = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": audio_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "annotation_guidance": (
            "Add one speech_segments entry per continuous speech interval. "
            "Times are seconds from the beginning of the WAV file; end is exclusive. "
            "Leave speech_segments empty only when the recording contains no speech."
        ),
        "recordings": recordings,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    return dataset


def load_dataset(path: Path) -> dict[str, Any]:
    """Load a dataset JSON document and validate its top-level structure."""
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or dataset.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected dataset schema_version={SCHEMA_VERSION}.")
    if not isinstance(dataset.get("recordings"), list) or not dataset["recordings"]:
        raise ValueError("Dataset must contain a non-empty 'recordings' list.")
    return dataset


def validate_dataset(dataset: dict[str, Any]) -> list[str]:
    """Return validation errors for recording metadata and speech intervals."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for recording_index, recording in enumerate(dataset["recordings"]):
        prefix = f"recordings[{recording_index}]"
        recording_id = recording.get("recording_id")
        if not isinstance(recording_id, str) or not recording_id.strip():
            errors.append(f"{prefix}: recording_id must be a non-empty string.")
        elif recording_id in seen_ids:
            errors.append(f"{prefix}: duplicate recording_id '{recording_id}'.")
        else:
            seen_ids.add(recording_id)

        duration = recording.get("duration_seconds")
        if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            errors.append(f"{prefix}: duration_seconds must be positive and finite.")
            continue

        intervals = recording.get("speech_segments")
        if not isinstance(intervals, list):
            errors.append(f"{prefix}: speech_segments must be a list.")
            continue

        previous_start = -1.0
        previous_end = -1.0
        for interval_index, interval in enumerate(intervals):
            item_prefix = f"{prefix}.speech_segments[{interval_index}]"
            if not isinstance(interval, dict):
                errors.append(f"{item_prefix}: interval must be an object.")
                continue
            start = interval.get("start_seconds")
            end = interval.get("end_seconds")
            if not _is_finite_number(start) or not _is_finite_number(end):
                errors.append(f"{item_prefix}: start_seconds/end_seconds must be finite numbers.")
                continue
            if start < 0 or end <= start or end > duration:
                errors.append(
                    f"{item_prefix}: require 0 <= start < end <= {duration:.3f}s."
                )
            if start < previous_start:
                errors.append(f"{item_prefix}: intervals must be sorted by start_seconds.")
            if start < previous_end:
                errors.append(f"{item_prefix}: speech intervals must not overlap.")
            previous_start = start
            previous_end = end
    return errors


def _is_finite_number(value: Any) -> bool:
    """Return whether a value is a finite integer or floating-point number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def interval_contains(time_seconds: float, intervals: Iterable[dict[str, Any]]) -> bool:
    """Check whether a timestamp lies inside any half-open speech interval."""
    return any(
        interval["start_seconds"] <= time_seconds < interval["end_seconds"]
        for interval in intervals
    )


def calculate_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    """Calculate frame-level classification metrics from a confusion matrix."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tp + fp + fn + tn
    return {
        "true_positive_frames": tp,
        "false_positive_frames": fp,
        "false_negative_frames": fn,
        "true_negative_frames": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "accuracy": (tp + tn) / total if total else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "evaluated_frames": total,
    }


def _is_boundary_frame(
    frame_center: float,
    intervals: list[dict[str, Any]],
    tolerance_seconds: float,
) -> bool:
    """Return whether a frame center lies within the exclusion collar of any speech boundary."""
    if tolerance_seconds <= 0:
        return False

    for interval in intervals:
        start = float(interval["start_seconds"])
        end = float(interval["end_seconds"])
        if abs(frame_center - start) <= tolerance_seconds:
            return True
        if abs(frame_center - end) <= tolerance_seconds:
            return True
    return False


def _update_confusion(
    confusion: list[int],
    truth: bool,
    prediction: bool,
) -> None:
    """Increment a mutable [TP, FP, FN, TN] confusion-count list."""
    if truth and prediction:
        confusion[0] += 1
    elif prediction and not truth:
        confusion[1] += 1
    elif truth and not prediction:
        confusion[2] += 1
    else:
        confusion[3] += 1


def evaluate_trace(
    dataset: dict[str, Any],
    trace_path: Path,
    variant: str,
    hop_ms: float = DEFAULT_HOP_MS,
    boundary_tolerance_ms: float = 20.0,
) -> dict[str, Any]:
    """Compare VAD frames with annotations using strict and boundary-collar metrics.

    The tolerant score excludes frames whose centers are within the configured
    tolerance of any annotated speech start or end. It does not expand speech
    intervals, so it cannot artificially turn nearby false positives into true
    positives. Strict metrics are retained alongside tolerant metrics.
    """
    if not _is_finite_number(hop_ms) or hop_ms <= 0:
        raise ValueError("hop_ms must be a positive finite number.")
    if not _is_finite_number(boundary_tolerance_ms) or boundary_tolerance_ms < 0:
        raise ValueError("boundary_tolerance_ms must be a finite number >= 0.")

    recording_by_trace_name = {
        recording.get("trace_segment", recording["recording_id"]): recording
        for recording in dataset["recordings"]
    }
    strict_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    tolerant_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    ignored_boundary_frames: dict[str, int] = defaultdict(int)
    frame_duration = hop_ms / 1000.0
    tolerance_seconds = boundary_tolerance_ms / 1000.0
    seen_trace_names: set[str] = set()

    with trace_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"segment", "variant", "phase", "frame_index", "is_speech"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Trace CSV is missing columns: {', '.join(sorted(missing))}")

        for row in reader:
            if row["variant"] != variant or row["phase"] != "recording":
                continue

            trace_name = row["segment"]
            recording = recording_by_trace_name.get(trace_name)
            if recording is None:
                continue

            seen_trace_names.add(trace_name)
            frame_index = int(row["frame_index"])
            frame_center = (frame_index + 0.5) * frame_duration
            truth = interval_contains(frame_center, recording["speech_segments"])
            prediction_text = row["is_speech"].strip().lower()
            if prediction_text not in {"true", "false", "1", "0"}:
                raise ValueError(f"Invalid is_speech value: {row['is_speech']!r}")
            prediction = prediction_text in {"true", "1"}

            _update_confusion(strict_counts[trace_name], truth, prediction)
            if _is_boundary_frame(
                frame_center,
                recording["speech_segments"],
                tolerance_seconds,
            ):
                ignored_boundary_frames[trace_name] += 1
                continue
            _update_confusion(tolerant_counts[trace_name], truth, prediction)

    per_recording: dict[str, Any] = {}
    strict_aggregate = [0, 0, 0, 0]
    tolerant_aggregate = [0, 0, 0, 0]
    total_ignored = 0

    for trace_name, recording in recording_by_trace_name.items():
        if trace_name not in seen_trace_names:
            continue

        strict_confusion = strict_counts[trace_name]
        tolerant_confusion = tolerant_counts[trace_name]
        for index, value in enumerate(strict_confusion):
            strict_aggregate[index] += value
        for index, value in enumerate(tolerant_confusion):
            tolerant_aggregate[index] += value

        ignored = ignored_boundary_frames[trace_name]
        total_ignored += ignored
        per_recording[recording["recording_id"]] = {
            "trace_segment": trace_name,
            "speech_duration_seconds": sum(
                interval["end_seconds"] - interval["start_seconds"]
                for interval in recording["speech_segments"]
            ),
            "strict": calculate_metrics(*strict_confusion),
            "boundary_tolerant": calculate_metrics(*tolerant_confusion),
            "ignored_boundary_frames": ignored,
        }

    if not per_recording:
        raise ValueError(
            "No matching recording rows found. Check trace_segment values and variant name."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": "frame_level_vad_evaluation",
        "variant": variant,
        "frame_hop_ms": hop_ms,
        "boundary_tolerance_ms": boundary_tolerance_ms,
        "annotation_file_dataset_id": dataset.get("dataset_id"),
        "trace_file": trace_path.name,
        "ground_truth_rule": "Frame center inside [start_seconds, end_seconds).",
        "boundary_tolerance_rule": (
            "For tolerant metrics, exclude frame centers within ±boundary_tolerance_ms "
            "of every annotated speech start/end. Strict metrics include all frames."
        ),
        "strict_aggregate": calculate_metrics(*strict_aggregate),
        "boundary_tolerant_aggregate": calculate_metrics(*tolerant_aggregate),
        "ignored_boundary_frames": total_ignored,
        "per_recording": per_recording,
        "limitations": [
            "Boundary-collar scoring excludes uncertain boundary frames; "
            "it does not widen speech intervals.",
            "The collar is applied symmetrically around every annotated speech start and end.",
            "Frame-level metrics depend on the chosen frame hop and annotation completeness.",
            "Only recordings with matching trace_segment values are evaluated.",
            "Precision/recall are meaningful only when speech "
            "intervals are manually annotated completely.",
            "The legacy VAD must have its own trace in the same "
            "CSV schema to be evaluated by this command.",
        ],
    }


def main() -> None:
    """Run dataset preparation, validation, or frame-level VAD evaluation."""
    parser = argparse.ArgumentParser(
        description="Prepare and evaluate manually annotated CAEVRIS VAD datasets."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Create an annotation JSON template.")
    prepare_parser.add_argument("--audio-dir", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, default=Path("vad_annotations.json"))

    validate_parser = subparsers.add_parser("validate", help="Validate annotation JSON.")
    validate_parser.add_argument("--annotations", type=Path, required=True)

    evaluate_parser = subparsers.add_parser("evaluate",
                                            help="Evaluate a VAD trace against annotations.")
    evaluate_parser.add_argument("--annotations", type=Path, required=True)
    evaluate_parser.add_argument("--trace", type=Path, required=True)
    evaluate_parser.add_argument("--variant", required=True)
    evaluate_parser.add_argument("--hop-ms", type=float, default=DEFAULT_HOP_MS)
    evaluate_parser.add_argument(
        "--boundary-tolerance-ms", type=float, default=20.0,
        help="Symmetric exclusion collar around each speech boundary (default: 20 ms).",
    )
    evaluate_parser.add_argument("--output",
                                 type=Path,
                                 default=Path("vad_ground_truth_report.json"))

    args = parser.parse_args()
    if args.command == "prepare":
        dataset = prepare_dataset(args.audio_dir, args.output)
        print(f"Created annotation template: {args.output}")
        print(f"Recordings: {len(dataset['recordings'])}")
    elif args.command == "validate":
        dataset = load_dataset(args.annotations)
        errors = validate_dataset(dataset)
        if errors:
            print("Annotation errors:")
            for error in errors:
                print(f" - {error}")
            raise SystemExit(1)
        print(f"Annotations valid: {len(dataset['recordings'])} recordings.")
    elif args.command == "evaluate":
        dataset = load_dataset(args.annotations)
        errors = validate_dataset(dataset)
        if errors:
            raise SystemExit("Invalid annotations:\n" + "\n".join(errors))
        report = evaluate_trace(
            dataset,
            args.trace,
            args.variant,
            args.hop_ms,
            args.boundary_tolerance_ms,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Strict metrics:")
        print(json.dumps(report["strict_aggregate"], indent=2))
        print("\nBoundary-tolerant metrics:")
        print(json.dumps(report["boundary_tolerant_aggregate"], indent=2))
        print(f"\nIgnored boundary frames: {report['ignored_boundary_frames']}")
        print(f"Report written: {args.output}")


if __name__ == "__main__":
    main()

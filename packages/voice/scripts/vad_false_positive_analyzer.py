"""Analyze frame-level false positives in the CAEVRIS feature-based VAD.

Run from packages/voice:
    uv run python scripts/vad_false_positive_analyzer.py \
        --annotations recordings/calibration/vad_annotations.json \
        --trace recordings/calibration/vad_hold_smoothing_tuning_trace.csv \
        --variant feature_baseline \
        --output recordings/calibration/fp_analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureConfig, FeatureExtractor


FEATURE_NAMES = (
    "rms_dbfs",
    "zero_crossing_rate",
    "spectral_centroid_hz",
    "spectral_flatness",
    "spectral_flux",
)


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono PCM16 WAV file and return normalized float audio and rate."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.getnframes()
        raw = wav_file.readframes(frames)

    if channels != 1 or sample_width != 2:
        raise ValueError(f"{path}: expected mono PCM16 WAV.")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return audio, sample_rate


def load_annotations(path: Path) -> dict[str, dict[str, Any]]:
    """Load annotation metadata indexed by trace segment name."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    recordings = payload.get("recordings")
    if not isinstance(recordings, list):
        raise ValueError("Annotation file must contain a recordings list.")
    result = {}
    for recording in recordings:
        key = recording.get("trace_segment", recording.get("recording_id"))
        if not key:
            raise ValueError("Every recording needs a trace_segment or recording_id.")
        result[str(key)] = recording
    return result


def load_trace(path: Path, variant: str) -> dict[str, dict[int, bool]]:
    """Load predicted speech decisions for one VAD variant and recording."""
    predictions: dict[str, dict[int, bool]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"segment", "variant", "frame_index", "is_speech"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"Trace CSV must contain columns: {sorted(required)}")
        for row in reader:
            if row["variant"] != variant or row.get("phase", "recording") != "recording":
                continue
            segment = row["segment"]
            index = int(row["frame_index"])
            value = row["is_speech"].strip().lower()
            if value not in {"true", "false", "1", "0"}:
                raise ValueError(f"Invalid is_speech value: {value!r}")
            predictions[segment][index] = value in {"true", "1"}
    return predictions


def interval_contains(time_seconds: float, intervals: list[dict[str, Any]]) -> bool:
    """Return whether a frame center lies inside any annotated speech interval."""
    return any(
        float(interval["start_seconds"]) <= time_seconds < float(interval["end_seconds"])
        for interval in intervals
    )


def is_boundary_frame(
    time_seconds: float,
    intervals: list[dict[str, Any]],
    tolerance_seconds: float,
) -> bool:
    """Identify uncertain frames close to any annotated speech boundary."""
    return any(
        abs(time_seconds - boundary) <= tolerance_seconds
        for interval in intervals
        for boundary in (
            float(interval["start_seconds"]),
            float(interval["end_seconds"]),
        )
    )


def calculate_auc(positive: np.ndarray, negative: np.ndarray) -> float | None:
    """Calculate rank-based ROC AUC, returning None when either class is empty."""
    if positive.size == 0 or negative.size == 0:
        return None
    values = np.concatenate((positive, negative))
    ranks = np.argsort(np.argsort(values, kind="mergesort"), kind="mergesort") + 1
    positive_ranks = ranks[: positive.size]
    return float(
        (positive_ranks.sum() - positive.size * (positive.size + 1) / 2)
        / (positive.size * negative.size)
    )


def describe(values: np.ndarray) -> dict[str, float | int | None]:
    """Summarize a feature distribution with robust quantiles and dispersion."""
    if values.size == 0:
        return {
            "count": 0, "mean": None, "std": None, "min": None, "q10": None,
            "q25": None, "median": None, "q75": None, "q90": None, "max": None,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "q10": float(np.quantile(values, 0.10)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
    }


def analyze_recording(
    segment: str,
    recording: dict[str, Any],
    predictions: dict[int, bool],
    annotations_path: Path,
    extractor: FeatureExtractor,
    boundary_tolerance_ms: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract acoustic features and classify each frame for one recording."""
    audio_path = annotations_path.parent / recording["file"]
    if not audio_path.exists():
        raise FileNotFoundError(f"Recording not found: {audio_path}")

    audio, sample_rate = load_wav(audio_path)
    if sample_rate != extractor.config.sample_rate:
        raise ValueError(
            f"{audio_path}: sample rate {sample_rate} does not match "
            f"{extractor.config.sample_rate}."
        )

    extracted = extractor.extract(audio)
    acoustic = compute_acoustic_features(extracted)
    arrays = (
        acoustic.rms,
        acoustic.zero_crossing_rate,
        acoustic.spectral_centroid,
        acoustic.spectral_flatness,
        acoustic.spectral_flux,
    )
    frame_count = len(acoustic.rms)
    if len(predictions) != frame_count:
        missing = sorted(set(range(frame_count)) - set(predictions))
        extra = sorted(set(predictions) - set(range(frame_count)))
        raise ValueError(
            f"{segment}: trace/audio frame mismatch ({len(predictions)} vs "
            f"{frame_count}); missing={missing[:5]}, extra={extra[:5]}."
        )

    intervals = recording.get("speech_segments", [])
    hop_seconds = extractor.config.hop_length_ms / 1000.0
    collar_seconds = boundary_tolerance_ms / 1000.0
    rows: list[dict[str, Any]] = []

    for index in range(frame_count):
        center = (index + 0.5) * hop_seconds
        truth = interval_contains(center, intervals)
        predicted = predictions[index]
        boundary = is_boundary_frame(center, intervals, collar_seconds)
        if truth and predicted:
            category = "TP"
        elif predicted and not truth:
            category = "FP"
        elif truth and not predicted:
            category = "FN"
        else:
            category = "TN"

        row = {
            "segment": segment,
            "frame_index": index,
            "frame_center_seconds": center,
            "ground_truth_speech": truth,
            "predicted_speech": predicted,
            "boundary_excluded": boundary,
            "classification": category,
            "rms_dbfs": 20.0 * np.log10(max(float(arrays[0][index]), 1e-12)),
            "zero_crossing_rate": float(arrays[1][index]),
            "spectral_centroid_hz": float(arrays[2][index]),
            "spectral_flatness": float(arrays[3][index]),
            "spectral_flux": float(arrays[4][index]),
        }
        rows.append(row)

    eligible = [row for row in rows if not row["boundary_excluded"]]
    counts = {
        category: sum(row["classification"] == category for row in eligible)
        for category in ("TP", "FP", "FN", "TN")
    }
    return rows, {
        "segment": segment,
        "audio_file": str(audio_path),
        "sample_rate": sample_rate,
        "frames": frame_count,
        "boundary_excluded_frames": sum(row["boundary_excluded"] for row in rows),
        "counts_outside_boundary_collar": counts,
    }


def build_feature_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare feature distributions across TP, FP, FN, and TN frame groups."""
    eligible = [row for row in rows if not row["boundary_excluded"]]
    groups = {
        group: [row for row in eligible if row["classification"] == group]
        for group in ("TP", "FP", "FN", "TN")
    }
    comparisons: dict[str, Any] = {}
    for feature in FEATURE_NAMES:
        values = {
            group: np.asarray([row[feature] for row in group_rows], dtype=np.float64)
            for group, group_rows in groups.items()
        }
        fp = values["FP"]
        tp = values["TP"]
        tn = values["TN"]
        comparisons[feature] = {
            "distributions": {group: describe(group_values) for group, group_values in values.items()},
            "fp_vs_tp": {
                "median_difference_fp_minus_tp": (
                    float(np.median(fp) - np.median(tp)) if fp.size and tp.size else None
                ),
                "auc_fp_as_positive_vs_tp": calculate_auc(fp, tp),
            },
            "fp_vs_tn": {
                "median_difference_fp_minus_tn": (
                    float(np.median(fp) - np.median(tn)) if fp.size and tn.size else None
                ),
                "auc_fp_as_positive_vs_tn": calculate_auc(fp, tn),
            },
        }
    return comparisons


def main() -> None:
    """Run the false-positive feature analysis and write CSV and JSON reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--variant", default="feature_baseline")
    parser.add_argument("--output", type=Path, default=Path("vad_fp_analysis"))
    parser.add_argument("--boundary-tolerance-ms", type=float, default=20.0)
    args = parser.parse_args()

    if args.boundary_tolerance_ms < 0 or not np.isfinite(args.boundary_tolerance_ms):
        parser.error("--boundary-tolerance-ms must be finite and >= 0.")

    annotations = load_annotations(args.annotations)
    predictions = load_trace(args.trace, args.variant)
    extractor = FeatureExtractor(
        FeatureConfig(sample_rate=16000, frame_length_ms=25.0, hop_length_ms=10.0)
    )

    all_rows: list[dict[str, Any]] = []
    recording_summaries = []
    for segment, recording in annotations.items():
        if segment not in predictions:
            continue
        rows, summary = analyze_recording(
            segment,
            recording,
            predictions[segment],
            args.annotations,
            extractor,
            args.boundary_tolerance_ms,
        )
        all_rows.extend(rows)
        recording_summaries.append(summary)

    if not all_rows:
        raise RuntimeError(f"No matching recordings found for variant {args.variant!r}.")

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "vad_frame_features.csv"
    json_path = args.output / "vad_false_positive_analysis.json"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    report = {
        "experiment": "vad_false_positive_feature_analysis",
        "variant": args.variant,
        "feature_config": {
            "sample_rate": extractor.config.sample_rate,
            "frame_length_ms": extractor.config.frame_length_ms,
            "hop_length_ms": extractor.config.hop_length_ms,
        },
        "boundary_tolerance_ms": args.boundary_tolerance_ms,
        "boundary_rule": "Frames within the symmetric boundary collar are excluded from feature-group comparisons.",
        "recordings": recording_summaries,
        "aggregate_counts_outside_boundary_collar": {
            category: sum(
                row["classification"] == category and not row["boundary_excluded"]
                for row in all_rows
            )
            for category in ("TP", "FP", "FN", "TN")
        },
        "feature_comparisons": build_feature_comparison(all_rows),
        "interpretation_note": (
            "AUC is a univariate ranking diagnostic, not a trained classifier score. "
            "For fp_vs_tp, values above 0.5 mean the feature tends to be higher on "
            "false-positive frames; values below 0.5 mean it tends to be lower."
        ),
        "files": {
            "frame_features_csv": csv_path.name,
            "report_json": json_path.name,
        },
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    counts = report["aggregate_counts_outside_boundary_collar"]
    print(f"Variant: {args.variant}")
    print(f"Frames: {len(all_rows)}")
    print(f"TP={counts['TP']} FP={counts['FP']} FN={counts['FN']} TN={counts['TN']}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print("\nFP vs TP (univariate AUC):")
    for feature, comparison in report["feature_comparisons"].items():
        auc = comparison["fp_vs_tp"]["auc_fp_as_positive_vs_tp"]
        print(f"  {feature}: {'n/a' if auc is None else f'{auc:.3f}'}")


if __name__ == "__main__":
    main()

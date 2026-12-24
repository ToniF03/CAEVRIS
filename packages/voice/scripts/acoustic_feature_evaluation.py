"""Evaluate acoustic feature distributions on CAEVRIS calibration recordings."""

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np

from caevris_voice.audio.features.acoustic import compute_acoustic_features
from caevris_voice.audio.features.extractor import FeatureExtractor


def load_pcm16_mono(path: Path, expected_sample_rate: int) -> tuple[np.ndarray, int]:
    """Load a PCM16 WAV file and return normalized mono float audio.

    Stereo files are downmixed by averaging their channels. Other sample
    widths and sample rates are rejected to avoid silent format conversion.
    """
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        frames = wav_file.readframes(wav_file.getnframes())

    if compression != "NONE":
        raise ValueError(f"{path.name}: compressed WAV is not supported.")
    if sample_width != 2:
        raise ValueError(f"{path.name}: expected 16-bit PCM audio.")
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"{path.name}: expected {expected_sample_rate} Hz, got {sample_rate} Hz."
        )
    if channels not in (1, 2):
        raise ValueError(f"{path.name}: expected mono or stereo audio.")

    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)

    if audio.size == 0:
        raise ValueError(f"{path.name}: audio file is empty.")

    return audio, sample_rate


def summarize(values: np.ndarray) -> dict[str, float]:
    """Calculate robust distribution statistics for one feature."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "min": float("nan"),
            "p10": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "max": float("nan"),
        }

    quantiles = np.percentile(finite, [10, 50, 90])
    return {
        "min": float(np.min(finite)),
        "p10": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "max": float(np.max(finite)),
    }


def evaluate_recording(
    path: Path,
    extractor: FeatureExtractor,
) -> tuple[dict, list[dict]]:
    """Extract acoustic features and summarize a single calibration recording."""
    audio, sample_rate = load_pcm16_mono(path, extractor.config.sample_rate)
    extracted = extractor.extract(audio)
    acoustic = compute_acoustic_features(extracted)

    rms_dbfs = 20.0 * np.log10(np.maximum(acoustic.rms, 1e-12))
    arrays = {
        "rms_dbfs": rms_dbfs,
        "zero_crossing_rate": acoustic.zero_crossing_rate,
        "spectral_centroid_hz": acoustic.spectral_centroid,
        "spectral_flatness": acoustic.spectral_flatness,
        "spectral_flux": acoustic.spectral_flux,
    }

    frame_duration = extractor.config.hop_length_samples / sample_rate
    summary = {
        "file": path.name,
        "duration_seconds": float(audio.size / sample_rate),
        "frame_count": int(acoustic.rms.size),
        "frame_hop_ms": float(frame_duration * 1000.0),
        "features": {name: summarize(values) for name, values in arrays.items()},
    }

    rows = []
    for frame_index in range(acoustic.rms.size):
        rows.append(
            {
                "file": path.name,
                "frame_index": frame_index,
                "time_seconds": frame_index * frame_duration,
                "rms_dbfs": float(rms_dbfs[frame_index]),
                "zero_crossing_rate": float(acoustic.zero_crossing_rate[frame_index]),
                "spectral_centroid_hz": float(acoustic.spectral_centroid[frame_index]),
                "spectral_flatness": float(acoustic.spectral_flatness[frame_index]),
                "spectral_flux": float(acoustic.spectral_flux[frame_index]),
            }
        )

    return summary, rows


def write_outputs(output_dir: Path, summaries: list[dict], rows: list[dict]) -> None:
    """Write JSON summaries and frame-level CSV diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "acoustic_feature_report.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2, ensure_ascii=False, allow_nan=False)

    csv_path = output_dir / "acoustic_feature_frames.csv"
    fieldnames = [
        "file",
        "frame_index",
        "time_seconds",
        "rms_dbfs",
        "zero_crossing_rate",
        "spectral_centroid_hz",
        "spectral_flatness",
        "spectral_flux",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"JSON report: {json_path}")
    print(f"Frame CSV:   {csv_path}")


def main() -> None:
    """Run feature evaluation for all WAV files in the calibration directory."""
    parser = argparse.ArgumentParser(
        description="Evaluate CAEVRIS acoustic features on calibration WAV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("recordings/calibration"),
        help="Directory containing calibration WAV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("recordings/calibration/feature_analysis"),
        help="Directory for JSON and CSV reports.",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    wav_files = sorted(args.input_dir.glob("*.wav"))
    if not wav_files:
        raise SystemExit(f"No WAV files found in: {args.input_dir}")

    extractor = FeatureExtractor()
    summaries = []
    all_rows = []

    try:
        from tqdm import tqdm
        file_iterator = tqdm(wav_files, desc="Analyzing recordings", unit="file")
    except ImportError:
        file_iterator = wav_files

    for wav_path in file_iterator:
        summary, rows = evaluate_recording(wav_path, extractor)
        summaries.append(summary)
        all_rows.extend(rows)

    write_outputs(args.output_dir, summaries, all_rows)

    for summary in summaries:
        print(f"\n{summary['file']} ({summary['duration_seconds']:.2f} s)")
        for feature_name, stats in summary["features"].items():
            print(
                f"  {feature_name:24s} "
                f"median={stats['median']:.4f} "
                f"p10={stats['p10']:.4f} "
                f"p90={stats['p90']:.4f}"
            )


if __name__ == "__main__":
    main()

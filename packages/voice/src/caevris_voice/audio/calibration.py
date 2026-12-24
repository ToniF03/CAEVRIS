
"""Noise calibration and background-level estimation for CAEVRIS."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AudioCalibration:
    """Store measured noise levels and calibration metadata."""

    sample_rate: int
    frame_length: int
    frame_count: int
    lower_percentile_dbfs: float
    median_dbfs: float
    upper_percentile_dbfs: float
    calibration_duration_seconds: float

    def to_dict(self) -> dict:
        """Convert calibration results into a JSON-compatible dictionary."""
        return asdict(self)


def _calculate_dbfs(audio: NDArray) -> float:
    """Calculate the RMS level of an audio block in dBFS."""
    rms = float(np.sqrt(np.mean(np.square(audio))))

    if rms <= 0.0:
        return float("-inf")

    return float(20.0 * np.log10(rms))


def calibrate_noise_floor(
    audio: NDArray,
    sample_rate: int = 16000,
    frame_length: int = 320,
) -> AudioCalibration:
    """Estimate background levels from a recording intended to contain silence."""
    signal = np.asarray(audio)

    if signal.ndim != 1:
        raise ValueError("Calibration audio must be mono.")

    if not np.issubdtype(signal.dtype, np.number):
        raise ValueError("Calibration audio must be numeric.")

    if signal.size == 0:
        raise ValueError("Calibration audio must not be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Calibration audio must contain finite values.")

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError("Sample rate must be an integer.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if isinstance(frame_length, bool) or not isinstance(frame_length, int):
        raise ValueError("Frame length must be an integer.")

    if frame_length <= 0:
        raise ValueError("Frame length must be positive.")

    signal = signal.astype(np.float64, copy=False)

    # Pad the final incomplete block so no samples are discarded.
    frame_count = int(np.ceil(signal.size / frame_length))
    padded_length = frame_count * frame_length

    padded = np.pad(
        signal,
        (0, padded_length - signal.size),
        mode="constant",
    )

    frames = padded.reshape(frame_count, frame_length)

    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))

    frame_dbfs = 20.0 * np.log10(
        np.maximum(frame_rms, 1e-12)
    )

    return AudioCalibration(
        sample_rate=sample_rate,
        frame_length=frame_length,
        frame_count=frame_count,
        lower_percentile_dbfs=float(np.percentile(frame_dbfs, 10)),
        median_dbfs=float(np.median(frame_dbfs)),
        upper_percentile_dbfs=float(np.percentile(frame_dbfs, 90)),
        calibration_duration_seconds=signal.size / sample_rate,
    )


def save_calibration(
    calibration: AudioCalibration,
    output_path: Path,
) -> None:
    """Save calibration metadata as a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(
            calibration.to_dict(),
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def load_calibration(input_path: Path) -> AudioCalibration:
    """Load and validate calibration metadata from a JSON file."""
    data = json.loads(input_path.read_text(encoding="utf-8"))

    calibration = AudioCalibration(**data)

    if calibration.sample_rate <= 0:
        raise ValueError("Invalid calibration sample rate.")

    if calibration.frame_length <= 0:
        raise ValueError("Invalid calibration frame length.")

    if calibration.frame_count <= 0:
        raise ValueError("Invalid calibration frame count.")

    if calibration.calibration_duration_seconds <= 0:
        raise ValueError("Invalid calibration duration.")

    levels = (
        calibration.lower_percentile_dbfs,
        calibration.median_dbfs,
        calibration.upper_percentile_dbfs,
    )

    if not all(np.isfinite(level) for level in levels):
        raise ValueError("Calibration levels must be finite.")

    if not (
        calibration.lower_percentile_dbfs
        <= calibration.median_dbfs
        <= calibration.upper_percentile_dbfs
    ):
        raise ValueError("Calibration percentiles are inconsistent.")

    return calibration

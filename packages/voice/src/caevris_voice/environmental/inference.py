"""Load a trained environmental CNN and classify mono WAV recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import wave

import numpy as np

from .features import LogMelConfig, extract_log_mel
from .model import CNNConfig, LABELS, build_cnn


@dataclass(frozen=True, slots=True)
class WindowPrediction:
    """Store the prediction and probabilities for one audio window."""

    start_seconds: float
    end_seconds: float
    label: str
    confidence: float
    probabilities: dict[str, float]


class EnvironmentalSoundClassifier:
    """Run the trained six-class environmental sound CNN on WAV recordings."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "cpu",
    ) -> None:
        """Load model weights and training-time normalization from a checkpoint."""
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required for environmental inference.") from error

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")

        # This is a locally produced CAEVRIS checkpoint containing NumPy
        # normalization arrays as well as the model state dictionary.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        checkpoint_labels = tuple(checkpoint.get("labels", ()))
        if checkpoint_labels != tuple(LABELS):
            raise ValueError(
                "Checkpoint labels do not match the current model labels. "
                f"Checkpoint={checkpoint_labels!r}, code={tuple(LABELS)!r}"
            )

        n_mels = int(checkpoint.get("n_mels", 64))
        self.model = build_cnn(CNNConfig(n_mels=n_mels, n_classes=len(LABELS)))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(device)
        self.model.eval()

        mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
        std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
        if mean.shape != (1, 1, n_mels) or std.shape != (1, 1, n_mels):
            raise ValueError(
                "Checkpoint normalization has an unexpected shape: "
                f"mean={mean.shape}, std={std.shape}, expected={(1, 1, n_mels)}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Checkpoint normalization contains invalid values.")

        self.device = device
        self.labels = tuple(LABELS)
        self.mean = mean
        self.std = std
        self.feature_config = LogMelConfig(n_mels=n_mels)

    def predict_feature_batch(self, features: np.ndarray) -> np.ndarray:
        """Classify a batch of unnormalized [198, 64] log-Mel matrices."""
        import torch

        values = np.asarray(features, dtype=np.float32)
        expected = (198, self.feature_config.n_mels)
        if values.ndim != 3 or values.shape[1:] != expected:
            raise ValueError(
                f"Expected feature batch [batch, {expected[0]}, {expected[1]}], "
                f"got {values.shape}."
            )
        if values.shape[0] == 0 or not np.isfinite(values).all():
            raise ValueError("Feature batch must be non-empty and finite.")

        normalized = (values - self.mean) / self.std
        tensor = torch.from_numpy(
            np.ascontiguousarray(normalized[:, None, :, :], dtype=np.float32)
        ).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1).cpu().numpy()
        return probabilities.astype(np.float32, copy=False)

    def predict_features(self, features: np.ndarray) -> dict[str, float]:
        """Classify one unnormalized [198, 64] log-Mel feature matrix."""
        values = np.asarray(features, dtype=np.float32)
        expected = (198, self.feature_config.n_mels)
        if values.shape != expected:
            raise ValueError(f"Expected one feature matrix with shape {expected}, got {values.shape}.")
        probabilities = self.predict_feature_batch(values[None, :, :])[0]
        return {
            label: float(probabilities[index])
            for index, label in enumerate(self.labels)
        }

    def predict_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        hop_seconds: float = 1.0,
        reject_threshold: float | None = None,
    ) -> list[WindowPrediction]:
        """Classify two-second windows and optionally reject low-confidence results."""
        if reject_threshold is not None and (
            not np.isfinite(reject_threshold) or not 0.0 <= reject_threshold <= 1.0
        ):
            raise ValueError("reject_threshold must be between 0 and 1.")
        from ..audio.resampling import resample_audio

        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        if not np.isfinite(hop_seconds) or hop_seconds <= 0 or hop_seconds > 2.0:
            raise ValueError("hop_seconds must be greater than 0 and at most 2.0.")

        signal = np.asarray(audio, dtype=np.float32)
        if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
            raise ValueError("audio must be a non-empty, finite mono signal.")
        if np.max(np.abs(signal)) > 1.0:
            raise ValueError("audio samples must be normalized to [-1, 1].")

        target_rate = self.feature_config.sample_rate
        if sample_rate != target_rate:
            signal = resample_audio(signal, sample_rate, target_rate)

        window_samples = round(self.feature_config.clip_seconds * target_rate)
        hop_samples = round(hop_seconds * target_rate)
        if signal.size <= window_samples:
            starts = [0]
        else:
            final_start = signal.size - window_samples
            starts = list(range(0, final_start + 1, hop_samples))
            if starts[-1] != final_start:
                starts.append(final_start)

        predictions: list[WindowPrediction] = []
        for start in starts:
            end = min(start + window_samples, signal.size)
            segment = signal[start:end]
            features = extract_log_mel(segment, self.feature_config)
            probabilities = self.predict_features(features)
            label = max(probabilities, key=probabilities.get)
            confidence = probabilities[label]
            if reject_threshold is not None and confidence < reject_threshold:
                label = "unknown"
            predictions.append(
                WindowPrediction(
                    start_seconds=start / target_rate,
                    end_seconds=end / target_rate,
                    label=label,
                    confidence=confidence,
                    probabilities=probabilities,
                )
            )
        return predictions

    def predict_wav(
        self,
        wav_path: str | Path,
        *,
        hop_seconds: float = 1.0,
        reject_threshold: float | None = None,
    ) -> list[WindowPrediction]:
        """Read a mono PCM16 WAV file and classify it in overlapping windows."""

        path = Path(wav_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        with wave.open(str(path), "rb") as wav_file:
            if wav_file.getnchannels() != 1:
                raise ValueError("Only mono WAV files are supported.")
            if wav_file.getsampwidth() != 2 or wav_file.getcomptype() != "NONE":
                raise ValueError("Expected uncompressed PCM16 WAV audio.")
            sample_rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size == 0:
            raise ValueError(f"WAV file contains no audio: {path}")
        return self.predict_audio(
            audio, sample_rate, hop_seconds=hop_seconds,
            reject_threshold=reject_threshold,
        )


def summarize_predictions(
    predictions: list[WindowPrediction],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Average window probabilities and return an overall top-k prediction."""
    if not predictions:
        raise ValueError("At least one window prediction is required.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    labels = tuple(predictions[0].probabilities)
    average = {
        label: float(np.mean([item.probabilities[label] for item in predictions]))
        for label in labels
    }
    ranking = sorted(average.items(), key=lambda item: item[1], reverse=True)
    return {
        "window_count": len(predictions),
        "unknown_window_count": sum(item.label == "unknown" for item in predictions),
        "coverage": sum(item.label != "unknown" for item in predictions) / len(predictions),
        "duration_seconds": predictions[-1].end_seconds,
        "top_predictions": [
            {"label": label, "probability": probability}
            for label, probability in ranking[: min(top_k, len(ranking))]
        ],
        "windows": [
            {
                "start_seconds": item.start_seconds,
                "end_seconds": item.end_seconds,
                "label": item.label,
                "confidence": item.confidence,
                "probabilities": item.probabilities,
            }
            for item in predictions
        ],
    }

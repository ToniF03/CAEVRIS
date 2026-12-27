"""Calibrate rejection on validation data and evaluate once on the test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from caevris_voice.environmental.inference import EnvironmentalSoundClassifier
from caevris_voice.environmental.model import LABELS
from caevris_voice.environmental.rejection import (
    evaluate_with_selected_threshold,
    select_reject_threshold,
)


def load_split(manifest_path: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one feature split and encode its labels in model order."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [record for record in payload["records"] if record["split"] == split]
    if not selected:
        raise ValueError(f"No records found for split {split!r}.")
    arrays = []
    targets = []
    for record in selected:
        if record["label"] not in LABELS:
            raise ValueError(f"Unsupported label: {record['label']!r}")
        feature_path = (manifest_path.parent / record["feature_path"]).resolve()
        arrays.append(np.load(feature_path, allow_pickle=False))
        targets.append(LABELS.index(record["label"]))
    return np.stack(arrays).astype(np.float32), np.asarray(targets, dtype=np.int64)


def predict_batches(
    classifier: EnvironmentalSoundClassifier,
    features: np.ndarray,
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Predict class probabilities in bounded batches to control memory use."""
    outputs = []
    for start in range(0, len(features), batch_size):
        outputs.append(classifier.predict_feature_batch(features[start:start + batch_size]))
    return np.concatenate(outputs, axis=0)


def main() -> int:
    """Run validation threshold selection followed by one test evaluation."""
    parser = argparse.ArgumentParser(
        description="Select a reject threshold on validation data and evaluate on test data."
    )
    parser.add_argument("manifest", type=Path, help="Feature manifest JSON.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--minimum-accuracy", type=float, default=0.70)
    parser.add_argument("--minimum-coverage", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    classifier = EnvironmentalSoundClassifier(args.checkpoint, device=args.device)
    validation_x, validation_y = load_split(args.manifest, "validation")
    validation_probabilities = predict_batches(
        classifier, validation_x, batch_size=args.batch_size
    )
    selection = select_reject_threshold(
        validation_probabilities,
        validation_y,
        minimum_accuracy=args.minimum_accuracy,
        minimum_coverage=args.minimum_coverage,
    )
    report = {
        "policy": "maximum validation coverage subject to minimum selective accuracy",
        "minimum_accuracy": args.minimum_accuracy,
        "minimum_coverage": args.minimum_coverage,
        "validation": selection,
        "test": None,
        "warning": (
            "Softmax confidence is not a calibrated probability. The threshold "
            "is an operating point for this dataset, not a guarantee on other microphones "
            "or real-world recordings."
        ),
    }
    if selection["status"] == "ok":
        test_x, test_y = load_split(args.manifest, "test")
        test_probabilities = predict_batches(
            classifier, test_x, batch_size=args.batch_size
        )
        report["test"] = evaluate_with_selected_threshold(
            test_probabilities, test_y, selection["recommended_threshold"]
        )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

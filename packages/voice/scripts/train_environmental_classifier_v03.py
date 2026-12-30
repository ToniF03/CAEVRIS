"""Train the CAEVRIS Environmental Sound Classifier V0.3."""
from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.train_v03 import train_classifier


def main() -> int:
    """Parse training options and execute the reproducible V0.3 run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_manifest")
    parser.add_argument(
        "--output",
        default="models/environmental/v03",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Do not read or evaluate the test split (recommended for smoke runs).",
    )
    args = parser.parse_args()
    result = train_classifier(
        args.feature_manifest,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device_name=args.device,
        num_workers=args.num_workers,
        evaluate_test=not args.skip_test_evaluation,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

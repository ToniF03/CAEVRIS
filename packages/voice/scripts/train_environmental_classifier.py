"""Train or smoke-test the CAEVRIS environmental sound CNN."""

from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.training import run_model_smoke_test, train_classifier


def main() -> int:
    """Parse training options and execute a smoke test or full training run."""
    parser = argparse.ArgumentParser(
        description="Smoke-test or train the six-class environmental sound classifier."
    )
    parser.add_argument("--manifest", help="Path to feature_manifest.json.")
    parser.add_argument(
        "--output",
        default="models/environmental",
        help="Directory for checkpoint and training report.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic forward/backward pass; does not use real dataset files.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        result = run_model_smoke_test(device=args.device, seed=args.seed)
    else:
        if not args.manifest:
            parser.error("--manifest is required unless --smoke-test is used.")
        result = train_classifier(
            args.manifest,
            args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device=args.device,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

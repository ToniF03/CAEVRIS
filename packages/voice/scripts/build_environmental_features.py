"""Command-line entry point for the Environmental Sound Classifier feature builder."""

from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.build_dataset import build_feature_dataset


def main() -> int:
    """Parse manifest paths and build the log-Mel feature dataset."""
    parser = argparse.ArgumentParser(
        description="Build log-Mel features from manually reviewed audio manifests."
    )
    parser.add_argument(
        "manifests",
        nargs="+",
        help="One or more dataset_manifest.json or review_manifest.json files.",
    )
    parser.add_argument(
        "--output",
        default="datasets/environmental/processed/features-v01",
        help="Output directory for .npy features and feature_manifest.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = build_feature_dataset(args.manifests, args.output, seed=args.seed)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

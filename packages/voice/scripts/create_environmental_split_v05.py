"""Create V0.5 environmental split manifests without recomputing features."""
from __future__ import annotations
import argparse
import json
from caevris_voice.environmental.split_generation import create_split_generation


def main() -> int:
    """Parse manifest paths and generate a new split version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_manifest")
    parser.add_argument("feature_manifest")
    parser.add_argument("--output", default="datasets/environmental/processed/split-v05")
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    report = create_split_generation(args.dataset_manifest, args.feature_manifest, args.output, seed=args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

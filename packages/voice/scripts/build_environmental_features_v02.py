"""Build the V0.2 environmental Log-Mel feature dataset."""
from __future__ import annotations
import argparse
import json
from caevris_voice.environmental.features_dataset import build_features


def main() -> int:
    """Parse paths and run deterministic environmental feature extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Merged V0.4 dataset_manifest.json.")
    parser.add_argument("--output", default="datasets/environmental/processed/features-v02")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = build_features(args.manifest, args.output, overwrite=args.overwrite)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

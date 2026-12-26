"""Import license-filtered FSD50K clips into the CAEVRIS dataset manifest."""

from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.fsd50k import import_fsd50k


def main() -> int:
    """Parse paths and write the normalized FSD50K manifest."""
    parser = argparse.ArgumentParser(description="Import a local FSD50K extraction.")
    parser.add_argument("dataset_root", help="Directory containing FSD50K.* folders.")
    parser.add_argument(
        "--output",
        default="datasets/environmental/external/fsd50k/manifest.json",
        help="Output manifest path.",
    )
    parser.add_argument("--no-eval", action="store_true", help="Do not import the official eval set.")
    args = parser.parse_args()
    result = import_fsd50k(args.dataset_root, args.output, include_eval=not args.no_eval)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

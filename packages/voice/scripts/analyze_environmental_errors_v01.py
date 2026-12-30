"""Run CAEVRIS environmental classifier error analysis."""
from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.error_analysis import analyze_environmental_errors


def main() -> int:
    """Parse command-line arguments and execute the error analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_manifest")
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--source-manifest",
        default=None,
        help="Original combined dataset manifest used to restore source_labels and source_subsource.",
    )
    parser.add_argument("--output", default="reports/environmental/error-analysis-v02")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    result = analyze_environmental_errors(
        args.feature_manifest,
        args.checkpoint,
        args.output,
        source_manifest=args.source_manifest,
        batch_size=args.batch_size,
        device_name=args.device,
        num_workers=args.num_workers,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

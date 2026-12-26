"""Create review clips from an environmental capture."""

from __future__ import annotations

import argparse
from pathlib import Path

from caevris_voice.environmental.events import (
    EventDetectionConfig,
    export_review_package,
)


def parse_args() -> argparse.Namespace:
    """Parse source recording, destination and event threshold options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--output", type=Path, default=Path("datasets/environmental/review"))
    parser.add_argument("--threshold-dbfs", type=float, default=-72.0)
    parser.add_argument("--background-clips", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    """Generate proposed event and background review clips."""
    args = parse_args()
    config = EventDetectionConfig(
        absolute_threshold_dbfs=args.threshold_dbfs,
        random_background_clips=args.background_clips,
    )
    result = export_review_package(args.wav, args.output, config)
    print(f"Proposed events: {result['events']}")
    print(f"Background clips: {result['background']}")
    print(f"Manifest: {args.output / 'review_manifest.json'}")
    print("Every clip is unreviewed; no automatic class label was assigned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

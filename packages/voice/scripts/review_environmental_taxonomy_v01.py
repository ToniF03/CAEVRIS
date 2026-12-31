"""Launch the local CAEVRIS environmental taxonomy audio-review interface."""
from __future__ import annotations
import argparse
from caevris_voice.environmental.taxonomy_review import run_review_server


def main() -> int:
    """Parse CLI arguments and launch the local review server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", help="Combined dataset manifest JSON")
    parser.add_argument("--decisions", default="reports/environmental/taxonomy-review-v01/decisions.json")
    parser.add_argument("--labels", nargs="*", default=None, help="Optional exact source labels to review")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_review_server(args.source_manifest, args.decisions, set(args.labels) if args.labels else None, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create one-row-per-record source-label diagnostics."""
from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.source_label_records import build_source_label_records


def main() -> int:
    """Parse arguments and generate record-level source-label reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions_csv")
    parser.add_argument("source_manifest")
    parser.add_argument("--output", default="reports/environmental/source-label-records-v01")
    args = parser.parse_args()
    result = build_source_label_records(
        args.predictions_csv, args.source_manifest, args.output
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

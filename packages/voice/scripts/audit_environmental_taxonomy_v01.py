"""Run the CAEVRIS environmental taxonomy audit."""
from __future__ import annotations

import argparse
import json

from caevris_voice.environmental.taxonomy_audit import audit_taxonomy


def main() -> int:
    """Parse command-line options and write taxonomy audit reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records_csv")
    parser.add_argument("--output", default="reports/environmental/taxonomy-audit-v01")
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--ambiguity-min-count", type=int, default=5)
    parser.add_argument("--ambiguity-min-share", type=float, default=0.10)
    parser.add_argument("--high-error-rate", type=float, default=0.40)
    args = parser.parse_args()
    result = audit_taxonomy(
        args.records_csv, args.output,
        min_support=args.min_support,
        ambiguity_min_count=args.ambiguity_min_count,
        ambiguity_min_share=args.ambiguity_min_share,
        high_error_rate=args.high_error_rate,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

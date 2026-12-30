"""Import ESC-50 and MUSAN into normalized CAEVRIS manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from caevris_voice.environmental.sources import import_esc50, import_musan


def main() -> int:
    """Parse dataset roots and write separate normalized source manifests."""
    parser = argparse.ArgumentParser(
        description="Import ESC-50 and MUSAN with per-source licensing and provenance."
    )
    parser.add_argument("--esc50-root", type=Path, default=Path(r"D:\Datasets\ESC-50"))
    parser.add_argument("--musan-root", type=Path, default=Path(r"D:\Datasets\musan"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/environmental/external"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    esc50_result = import_esc50(
        args.esc50_root,
        args.output / "esc50" / "manifest.json",
        seed=args.seed,
    )
    musan_result = import_musan(
        args.musan_root,
        args.output / "musan" / "manifest.json",
        seed=args.seed,
    )
    report = {
        "schema_version": 1,
        "esc50": esc50_result,
        "musan": musan_result,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "combined_import_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nCombined report: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

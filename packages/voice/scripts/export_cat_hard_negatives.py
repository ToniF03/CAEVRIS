"""Export manually marked cat-vocalization windows as hard-negative clips."""

from __future__ import annotations

import argparse
from pathlib import Path

from caevris_voice.pipeline.cat_export import export_confirmed_cat_events


def main() -> None:
    """Export cat clips from one capture session into the hard-negative folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/vad_classifier/raw/non_speech/cat"),
    )
    parser.add_argument("--context", type=float, default=0.5)
    parser.add_argument("--include-unconfirmed", action="store_true")
    args = parser.parse_args()
    paths = export_confirmed_cat_events(
        args.session_dir,
        args.output,
        context_seconds=args.context,
        include_unconfirmed=args.include_unconfirmed,
    )
    print(f"Exportierte Katzen-Hard-Negatives: {len(paths)}")
    for path in paths:
        print(f"  {path}")
    if not paths:
        raise SystemExit("Keine vollständigen Katzenereignisse zum Exportieren gefunden.")


if __name__ == "__main__":
    main()

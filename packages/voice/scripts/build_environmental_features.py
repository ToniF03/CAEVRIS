"""Build log-Mel features from reviewed environmental-audio manifests.

The command uses tqdm when available. If tqdm is missing, a small built-in
terminal progress bar is used instead, so progress feedback is not lost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Iterator
from typing import TypeVar

from caevris_voice.environmental.build_dataset import build_feature_dataset

_T = TypeVar("_T")


def _fallback_progress(
    iterable: Iterable[_T],
    *,
    desc: str = "Verarbeitung",
    unit: str = "Eintrag",
) -> Iterator[_T]:
    """Yield items while displaying a progress bar without external packages.

    A determinate bar is shown when the iterable has a known length. In
    non-interactive terminals, progress is printed as periodic status lines.
    """
    try:
        total = len(iterable)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        total = None

    is_terminal = bool(getattr(sys.stderr, "isatty", lambda: False)())
    width = 28
    started_at = time.monotonic()
    last_reported_percent = -1

    for completed, item in enumerate(iterable, start=1):
        yield item

        elapsed = time.monotonic() - started_at
        if total and total > 0:
            percent = min(100, int(completed * 100 / total))
            filled = min(width, int(width * completed / total))
            bar = "#" * filled + "-" * (width - filled)
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = max(0, total - completed)
            eta = remaining / rate if rate > 0 else 0.0
            message = (
                f"{desc}: [{bar}] {percent:3d}% "
                f"{completed}/{total} {unit} | "
                f"{rate:.2f} {unit}/s | ETA {eta:.1f}s"
            )
            if is_terminal:
                print(f"\r{message}", end="", file=sys.stderr, flush=True)
            elif percent == 100 or percent >= last_reported_percent + 10:
                print(message, file=sys.stderr, flush=True)
                last_reported_percent = percent
        else:
            message = f"{desc}: {completed} {unit} verarbeitet"
            if is_terminal:
                print(f"\r{message}", end="", file=sys.stderr, flush=True)
            elif completed == 1 or completed % 10 == 0:
                print(message, file=sys.stderr, flush=True)

    if is_terminal:
        print(file=sys.stderr, flush=True)


try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None


def progress(
    iterable: Iterable[_T],
    *,
    desc: str = "Verarbeitung",
    unit: str = "Eintrag",
) -> Iterable[_T]:
    """Return a tqdm progress iterator or the built-in fallback iterator."""
    if _tqdm is not None:
        return _tqdm(iterable, desc=desc, unit=unit)
    return _fallback_progress(iterable, desc=desc, unit=unit)


def main() -> int:
    """Parse manifest paths and build the log-Mel feature dataset."""
    parser = argparse.ArgumentParser(
        description="Build log-Mel features from reviewed audio manifests, including mixed external and local sources."
    )
    parser.add_argument(
        "manifests",
        nargs="+",
        help="One or more reviewed local or external dataset manifests.",
    )
    parser.add_argument(
        "--output",
        default="datasets/environmental/processed/features-v02",
        help="Output directory for .npy features and feature_manifest.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest_paths = progress(
        args.manifests,
        desc="Verarbeite Manifeste",
        unit="Manifest",
    )
    result = build_feature_dataset(manifest_paths, args.output, seed=args.seed)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line inference for the CAEVRIS environmental sound classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from caevris_voice.environmental.inference import (
    EnvironmentalSoundClassifier,
    summarize_predictions,
)


def main() -> int:
    """Parse inference options, classify a WAV file, and print JSON results."""
    parser = argparse.ArgumentParser(
        description="Classify a mono PCM16 WAV file with the CAEVRIS environmental CNN."
    )
    parser.add_argument("wav", type=Path, help="Input mono PCM16 WAV file.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/environmental/fsd50k-v01/environmental_cnn.pt"),
        help="Trained environmental_cnn.pt checkpoint.",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=1.0,
        help="Window step in seconds (default 1.0; model window is 2 seconds).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--reject-threshold",
        type=float,
        help="Return label 'unknown' when a window's maximum softmax score is below this value.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output file.")
    args = parser.parse_args()

    classifier = EnvironmentalSoundClassifier(args.checkpoint, device=args.device)
    predictions = classifier.predict_wav(
        args.wav,
        hop_seconds=args.hop_seconds,
        reject_threshold=args.reject_threshold,
    )
    result = summarize_predictions(predictions, top_k=args.top_k)
    result["input_wav"] = str(args.wav)
    result["checkpoint"] = str(args.checkpoint)
    result["device"] = classifier.device
    result["reject_threshold"] = args.reject_threshold

    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

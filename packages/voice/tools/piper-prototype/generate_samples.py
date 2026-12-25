"""Generate a small, review-only Piper TTS pronunciation test set."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import wave
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

LOGGER = logging.getLogger("piper_pronunciation_test")

UTTERANCES = {
    "wakeword_isolated": "Sävris",
    "wakeword_with_hey": "Hey Sävris",
    "wakeword_with_greeting": "Hallo Sävris",
}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 checksum of a generated audio file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_speeds(value: str) -> list[float]:
    """Parse and validate comma-separated Piper length-scale values."""
    try:
        speeds = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Speeds must be comma-separated numbers.") from exc

    if not speeds or any(not 0.5 <= speed <= 2.0 for speed in speeds):
        raise argparse.ArgumentTypeError("Each speed must be between 0.5 and 2.0.")
    if len(set(speeds)) != len(speeds):
        raise argparse.ArgumentTypeError("Speed values must be unique.")
    return speeds


def synthesize_one(
    voice: object,
    text: str,
    output_path: Path,
    length_scale: float,
    synthesis_config_type: type,
) -> dict[str, object]:
    """Synthesize one utterance and return measured WAV metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config = synthesis_config_type(
        length_scale=length_scale,
        normalize_audio=False,
        sentence_silence=0.0,
    )

    with wave.open(str(output_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=config)

    with wave.open(str(output_path), "rb") as wav_file:
        metadata = {
            "sample_rate": wav_file.getframerate(),
            "channels": wav_file.getnchannels(),
            "sample_width_bytes": wav_file.getsampwidth(),
            "frame_count": wav_file.getnframes(),
            "duration_seconds": wav_file.getnframes() / wav_file.getframerate(),
        }

    metadata["sha256"] = sha256_file(output_path)
    return metadata


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for a Piper voice test."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate Piper pronunciation samples. Outputs are for manual review "
            "only and are never added to the WakeNet dataset automatically."
        )
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to a Piper .onnx voice model.")
    parser.add_argument("--output", type=Path, default=Path("piper_pronunciation_review"))
    parser.add_argument(
        "--speeds",
        type=parse_speeds,
        default=parse_speeds("0.9,1.0,1.1"),
        help="Comma-separated Piper length_scale values (higher means slower).",
    )
    parser.add_argument(
        "--texts",
        nargs="*",
        choices=sorted(UTTERANCES),
        default=list(UTTERANCES),
        help="Utterance keys to synthesize.",
    )
    return parser


def main() -> int:
    """Load one Piper voice, generate pronunciation variants, and write a manifest."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_argument_parser().parse_args()

    if not args.model.is_file():
        LOGGER.error("Model file does not exist: %s", args.model)
        return 2

    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:
        LOGGER.error(
            "Piper is not installed in this environment. Install it with: "
            "uv pip install piper-tts"
        )
        return 2

    try:
        piper_version = version("piper-tts")
    except PackageNotFoundError:
        piper_version = "unknown"

    LOGGER.info("Loading Piper model: %s", args.model)
    voice = PiperVoice.load(str(args.model))

    model_dir = args.output / args.model.stem
    records: list[dict[str, object]] = []

    for utterance_key in args.texts:
        text = UTTERANCES[utterance_key]
        for length_scale in args.speeds:
            speed_label = f"length_{length_scale:.2f}".replace(".", "_")
            output_path = model_dir / utterance_key / f"{speed_label}.wav"
            LOGGER.info("Synthesizing %s at length_scale=%s", utterance_key, length_scale)

            audio_metadata = synthesize_one(
                voice=voice,
                text=text,
                output_path=output_path,
                length_scale=length_scale,
                synthesis_config_type=SynthesisConfig,
            )
            records.append(
                {
                    "utterance_key": utterance_key,
                    "text": text,
                    "model_file": str(args.model.resolve()),
                    "model_name": args.model.stem,
                    "provider": "piper",
                    "provider_version": piper_version,
                    "length_scale": length_scale,
                    "output_file": str(output_path.resolve()),
                    **audio_metadata,
                    "review_required": True,
                    "pronunciation_verified": False,
                    "dataset_eligible": False,
                }
            )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "manual_pronunciation_review",
        "warning": (
            "Generated files are not verified training samples. Listen to every "
            "file and confirm the intended CAEVRIS pronunciation before dataset use."
        ),
        "records": records,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / f"{args.model.stem}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOGGER.info("Generated %d files.", len(records))
    LOGGER.info("Manifest: %s", manifest_path.resolve())
    LOGGER.info("No files were imported into the WakeNet dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

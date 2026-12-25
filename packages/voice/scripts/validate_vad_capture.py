"""Validate the WAV, JSONL, and manifest produced by a CAEVRIS VAD capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave


def validate_capture(session_dir: Path) -> dict[str, object]:
    """Check audio format, sample counts, hashes, and phase-marker positions."""
    manifest_path = session_dir / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audio_path = session_dir / manifest["audio"]["path"]
    diagnostics_path = session_dir / manifest["diagnostics"]["path"]

    with wave.open(str(audio_path), "rb") as wav_file:
        params = {
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
            "sample_rate": wav_file.getframerate(),
            "samples": wav_file.getnframes(),
            "compression": wav_file.getcomptype(),
        }

    errors: list[str] = []
    if params["channels"] != 1:
        errors.append("WAV must be mono.")
    if params["sample_width"] != 2:
        errors.append("WAV must be PCM16.")
    if params["compression"] != "NONE":
        errors.append("WAV must be uncompressed PCM.")
    if params["sample_rate"] != manifest["audio"]["sample_rate"]:
        errors.append("WAV sample rate differs from manifest.")
    if params["samples"] != manifest["audio"]["samples"]:
        errors.append("WAV sample count differs from manifest.")

    for key, file_path in (("audio", audio_path), ("diagnostics", diagnostics_path)):
        expected_hash = manifest.get(key, {}).get("sha256")
        if expected_hash:
            digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if digest != expected_hash:
                errors.append(f"SHA-256 mismatch for {file_path.name}.")

    markers = manifest.get("phase_markers", [])
    previous = -1
    for marker in markers:
        sample_index = int(marker["sample_index"])
        if sample_index < previous:
            errors.append("Phase markers are not monotonically increasing.")
            break
        if sample_index > params["samples"]:
            errors.append(f"Phase marker {marker['phase']} exceeds WAV duration.")
            break
        previous = sample_index

    frame_count = 0
    marker_count = 0
    with diagnostics_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            if record.get("record_type") == "frame":
                frame_count += 1
                sample_index = record.get("sample_index")
                if sample_index is not None and not 0 <= int(sample_index) < params["samples"]:
                    errors.append(f"Frame sample index out of WAV range at line {line_number}.")
                    break
            elif record.get("record_type") == "phase_marker":
                marker_count += 1

    return {
        "valid": not errors,
        "errors": errors,
        "audio_duration_seconds": params["samples"] / params["sample_rate"],
        "audio_samples": params["samples"],
        "diagnostic_frames": frame_count,
        "diagnostic_phase_markers": marker_count,
        "manifest_phase_markers": len(markers),
    }


def main() -> None:
    """Parse a capture directory and print a concise validation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path, help="Ordner mit session.json")
    args = parser.parse_args()
    report = validate_capture(args.session_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Export manually marked cat-vocalization windows as hard-negative clips."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np


def load_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    """Load an uncompressed PCM16 WAV file and return normalized mono audio."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getcomptype() != "NONE" or wav_file.getsampwidth() != 2:
            raise ValueError("Expected uncompressed PCM16 WAV.")
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        samples = wav_file.getnframes()
        raw = wav_file.readframes(samples)
    if channels != 1:
        raise ValueError("Expected mono WAV.")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if audio.size != samples:
        raise ValueError("WAV payload length does not match its header.")
    return audio, sample_rate


def write_pcm16_mono(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write normalized mono float audio as an uncompressed PCM16 WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def export_confirmed_cat_events(
    session_dir: Path,
    output_dir: Path,
    *,
    context_seconds: float = 0.5,
    include_unconfirmed: bool = False,
) -> list[Path]:
    """Export manually marked cat windows with surrounding audio context."""
    manifest_path = session_dir / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("cat_audible_confirmed", False) and not include_unconfirmed:
        raise ValueError(
            "Cat audibility was not confirmed. Use --include-unconfirmed only for manual review."
        )
    if context_seconds < 0:
        raise ValueError("context_seconds must be non-negative")

    audio, sample_rate = load_pcm16_mono(session_dir / manifest["audio"]["path"])
    markers = manifest.get("phase_markers", [])
    exported: list[Path] = []
    for marker in markers:
        phase = str(marker.get("phase", ""))
        if not phase.startswith("cat_vocalization_"):
            continue
        suffix = phase.removeprefix("cat_vocalization_")
        start = int(marker["sample_index"])
        end_marker = next(
            (
                item for item in markers
                if item.get("phase") == f"background_after_cat_{suffix}"
                and int(item["sample_index"]) >= start
            ),
            None,
        )
        if end_marker is None:
            continue
        end = int(end_marker["sample_index"])
        padding = round(context_seconds * sample_rate)
        clip_start = max(0, start - padding)
        clip_end = min(audio.size, end + padding)
        if clip_end <= clip_start:
            continue

        clip_path = output_dir / f"{session_dir.name}_cat_{suffix}.wav"
        write_pcm16_mono(clip_path, audio[clip_start:clip_end], sample_rate)
        metadata = {
            "label": "non_speech",
            "subcategory": "cat_vocalization",
            "source_session": str(session_dir),
            "source_audio": manifest["audio"]["path"],
            "sample_rate": sample_rate,
            "clip_start_sample": clip_start,
            "clip_end_sample": clip_end,
            "marked_event_start_sample": start,
            "marked_event_end_sample": end,
            "context_seconds_each_side": context_seconds,
            "manual_boundaries_approximate": True,
            "cat_audible_confirmed": bool(manifest.get("cat_audible_confirmed")),
            "requires_human_audio_review": True,
        }
        clip_path.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exported.append(clip_path)
    return exported

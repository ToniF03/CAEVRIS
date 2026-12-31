# Created on 2026-12-31
# Author(s): Toni Fey
# License: MIT
# Description: Tests for MUSAN LibriVox annotation parsing and metadata import.

"""Tests for MUSAN LibriVox annotation parsing and metadata import."""

from __future__ import annotations

import json
import wave
from pathlib import Path

from caevris_voice.environmental.sources.musan import (
    import_musan,
    parse_librivox_annotations,
)


def _write_test_wav(path: Path) -> None:
    """Create a short mono PCM16 WAV file for importer tests."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 1600)


def test_parse_librivox_annotations(tmp_path: Path) -> None:
    """Parse valid language and gender annotations."""
    annotation_file = tmp_path / "ANNOTATIONS"
    annotation_file.write_text(
        "speech-librivox-0000 f german\n"
        "speech-librivox-0001 m english\n",
        encoding="utf-8",
    )

    annotations, counts = parse_librivox_annotations(annotation_file)

    assert annotations == {
        "speech-librivox-0000": {
            "language": "german",
            "speaker_gender": "f",
        },
        "speech-librivox-0001": {
            "language": "english",
            "speaker_gender": "m",
        },
    }
    assert counts["annotations_loaded"] == 2


def test_invalid_and_duplicate_annotations_are_counted(
    tmp_path: Path,
) -> None:
    """Reject malformed lines and retain the first duplicate annotation."""
    annotation_file = tmp_path / "ANNOTATIONS"
    annotation_file.write_text(
        "speech-librivox-0000 f german\n"
        "speech-librivox-0000 m english\n"
        "invalid-id f german\n"
        "speech-librivox-0001 unknown english\n"
        "speech-librivox-0002 m\n",
        encoding="utf-8",
    )

    annotations, counts = parse_librivox_annotations(annotation_file)

    assert len(annotations) == 1
    assert annotations["speech-librivox-0000"]["language"] == "german"
    assert counts["annotation_duplicate_ids"] == 1
    assert counts["annotation_invalid_lines"] == 3


def test_missing_annotation_file_is_reported(tmp_path: Path) -> None:
    """Return an empty mapping and report a missing annotation file."""
    annotations, counts = parse_librivox_annotations(
        tmp_path / "ANNOTATIONS"
    )

    assert annotations == {}
    assert counts["annotation_file_missing"] == 1


def test_import_musan_adds_librivox_metadata(
    tmp_path: Path,
) -> None:
    """Import LibriVox metadata without changing audio labels or splits."""
    root = tmp_path / "musan"
    librivox_dir = root / "speech" / "librivox"
    librivox_dir.mkdir(parents=True)

    (librivox_dir / "LICENSE").write_text(
        "Public Domain\n",
        encoding="utf-8",
    )

    for index in range(3):
        _write_test_wav(
            librivox_dir / f"speech-librivox-{index:04d}.wav"
        )

    (librivox_dir / "ANNOTATIONS").write_text(
        "speech-librivox-0000 f german\n"
        "speech-librivox-0001 m english\n",
        encoding="utf-8",
    )

    output = tmp_path / "manifest.json"
    result = import_musan(root, output, seed=42)

    manifest = json.loads(output.read_text(encoding="utf-8"))
    records = {
        record["source_dataset_id"]: record
        for record in manifest["records"]
    }

    assert result["imported"] == 3
    assert records["speech-librivox-0000"]["language"] == "german"
    assert records["speech-librivox-0000"]["speaker_gender"] == "f"

    assert records["speech-librivox-0001"]["language"] == "english"
    assert records["speech-librivox-0001"]["speaker_gender"] == "m"

    missing = records["speech-librivox-0002"]
    assert missing["language"] is None
    assert missing["speaker_gender"] is None
    assert missing["annotation_status"] == "missing"

    assert result["annotation_missing_for_audio"] == 1
    assert all(record["label"] == "human_speech" for record in records.values())
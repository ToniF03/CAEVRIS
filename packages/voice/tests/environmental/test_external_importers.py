"""Tests for license-aware ESC-50 and MUSAN importers."""

from __future__ import annotations

import json
from pathlib import Path
import wave

from caevris_voice.environmental.sources.common import (
    assign_group_splits,
    license_is_allowed,
    normalize_license,
)
from caevris_voice.environmental.sources.esc50 import _parse_clip_licenses, import_esc50
from caevris_voice.environmental.sources.musan import (
    DEFAULT_KEY,
    import_musan,
    parse_musan_license_file,
)


def test_license_normalization_and_policy() -> None:
    """Normalize attribution licenses and reject incompatible license families."""
    assert normalize_license("Attribution 3.0") == "CC-BY-3.0"
    assert normalize_license("CC BY-NC 3.0") == "CC-BY-NC-3.0"
    assert normalize_license("Attribution-Share Alike 3.0") == "CC-BY-SA-3.0"
    assert normalize_license("CC-Sampling+") == "CC-SAMPLING+"
    assert license_is_allowed("CC-BY-NC-3.0")
    assert not license_is_allowed("CC-BY-SA-3.0")
    assert not license_is_allowed("CC-SAMPLING+")


def test_group_splits_are_deterministic_and_disjoint() -> None:
    """Assign every source group to exactly one deterministic partition."""
    groups = [f"source-{index}" for index in range(100)]
    first = assign_group_splits(groups, seed=7)
    second = assign_group_splits(groups, seed=7)
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}


def test_parse_musan_block_license(tmp_path: Path) -> None:
    """Associate MUSAN IDs with the license declared in their metadata block."""
    license_file = tmp_path / "LICENSE"
    license_file.write_text(
        "CC BY 3.0\nhttps://example.test\n"
        "================================\n"
        "music-rfm-0001\nSong title\nArtist: Example\n"
        "================================\n"
        "music-rfm-0002\nOther title\nLicense: Attribution 3.0\n",
        encoding="utf-8",
    )
    parsed = parse_musan_license_file(license_file, subsource="rfm")
    assert parsed["music-rfm-0001"]["license"] == "CC-BY-3.0"
    assert parsed["music-rfm-0002"]["license"] == "CC-BY-3.0"


def test_parse_musan_does_not_infer_license_from_subsource_name(tmp_path: Path) -> None:
    """Do not infer Public Domain when the LICENSE file contains only IDs."""
    license_file = tmp_path / "LICENSE"
    license_file.write_text(
        "speech-librivox-0001\nspeech-librivox-0002\n",
        encoding="utf-8",
    )
    parsed = parse_musan_license_file(license_file, subsource="librivox")
    assert "speech-librivox-0001" not in parsed
    assert DEFAULT_KEY not in parsed


def test_parse_musan_explicit_subsource_wide_license(tmp_path: Path) -> None:
    """Retain a documented subsource-wide Public Domain declaration."""
    license_file = tmp_path / "LICENSE"
    license_file.write_text(
        "All LibriVox recordings are in the Public Domain.\n",
        encoding="utf-8",
    )
    parsed = parse_musan_license_file(license_file, subsource="librivox")
    assert parsed[DEFAULT_KEY]["license"] == "PUBLIC-DOMAIN"


def test_parse_esc50_per_clip_license(tmp_path: Path) -> None:
    """Parse filename-specific ESC-50 creator and license metadata."""
    license_file = tmp_path / "LICENSE"
    license_file.write_text(
        "- [1-100032-A.ogg]: derived from bark.wav (https://example.test/audio) "
        "by Creator [CC0]\n",
        encoding="utf-8",
    )
    parsed = _parse_clip_licenses(license_file)
    assert parsed["1-100032-a"]["license"] == "CC0"
    assert parsed["1-100032-a"]["creator"] == "Creator"


def _write_pcm16_wav(path: Path) -> None:
    """Create a short valid mono PCM16 WAV for importer tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)


def test_import_musan_fixture_uses_explicit_license(tmp_path: Path) -> None:
    """Import a LibriVox clip when its LICENSE explicitly grants Public Domain."""
    root = tmp_path / "musan"
    source = root / "speech" / "librivox"
    source.mkdir(parents=True)
    (source / "LICENSE").write_text(
        "All LibriVox recordings are in the Public Domain.\n",
        encoding="utf-8",
    )
    _write_pcm16_wav(source / "speech-librivox-0001.wav")
    output = tmp_path / "musan_manifest.json"
    result = import_musan(root, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert result["imported"] == 1
    assert payload["records"][0]["label"] == "human_speech"
    assert payload["records"][0]["license"] == "PUBLIC-DOMAIN"
    assert payload["records"][0]["split"] == "unassigned"


def test_import_esc50_fixture(tmp_path: Path) -> None:
    """Import a license-attributed ESC-50 clip and map its category."""
    root = tmp_path / "ESC-50"
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    (root / "meta" / "esc50.csv").write_text(
        "filename,fold,target,category,esc10,src_file,take\n"
        "1-100032-A-0.wav,1,0,dog,True,100032,A\n",
        encoding="utf-8",
    )
    (root / "LICENSE").write_text(
        "- [1-100032-A.ogg]: derived from bark.wav (https://example.test/audio) "
        "by Creator [CC0]\n",
        encoding="utf-8",
    )
    _write_pcm16_wav(root / "audio" / "1-100032-A-0.wav")
    output = root / "esc50_manifest.json"
    result = import_esc50(root, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert result["imported"] == 1
    assert payload["records"][0]["label"] == "animal_sound"
    assert payload["records"][0]["dataset_license"] == "CC-BY-NC-3.0"
    assert payload["records"][0]["license"] == "CC0"

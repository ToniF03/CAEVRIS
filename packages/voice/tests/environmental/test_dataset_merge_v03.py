"""Tests for safe cross-source environmental manifest merging."""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from caevris_voice.environmental.merge import merge_manifests


def _write_wav(path: Path, value: int = 0) -> str:
    """Create a short mono PCM16 fixture and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.full(1600, value, dtype="<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(samples.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(
    path: Path,
    source: str,
    record_id: str,
    label: str,
    split: str,
    audio: Path,
    group: str,
    *,
    audio_value: int | None = None,
) -> None:
    """Write one minimal normalized external source manifest."""
    digest = _write_wav(audio, value=audio_value if audio_value is not None else sum(
        ord(character) for character in record_id
    ))
    payload = {
        "source_dataset": source,
        "records": [{
            "record_id": record_id,
            "label": label,
            "audio_path": str(audio),
            "sample_rate": 16000,
            "split_group": group,
            "split": split,
            "source_dataset": source,
            "license": "CC0",
            "source_audio_sha256": digest,
            "review_status": "confirmed_by_dataset",
        }],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_three_source_manifests(
    tmp_path: Path,
    *,
    shared_audio: Path | None = None,
    shared_labels: tuple[str, str] = ("animal_sound", "impact_sound"),
    shared_splits: tuple[str, str] = ("train", "train"),
) -> tuple[Path, Path, Path]:
    """Create FSD50K, ESC-50, and MUSAN fixture manifests for merge tests."""
    fsd = tmp_path / "fsd.json"
    esc = tmp_path / "esc.json"
    musan = tmp_path / "musan.json"
    _write_manifest(
        fsd, "FSD50K", "f-1", shared_labels[0], shared_splits[0],
        shared_audio or tmp_path / "f.wav", "uploader-a",
        audio_value=111 if shared_audio else None,
    )
    _write_manifest(
        esc, "ESC-50", "e-1", shared_labels[1], shared_splits[1],
        shared_audio or tmp_path / "e.wav", "src-1",
        audio_value=111 if shared_audio else None,
    )
    _write_manifest(
        musan, "MUSAN", "m-1", "human_speech", "test",
        tmp_path / "m.wav", "speech-1",
    )
    return fsd, esc, musan


def test_merge_keeps_all_sources_and_namespaces_groups(tmp_path):
    """Merge distinct classes while retaining independent source group IDs."""
    fsd, esc, musan = _make_three_source_manifests(
        tmp_path, shared_labels=("animal_sound", "impact_sound")
    )
    # Give the first two sources different audio to test ordinary merging.
    _write_manifest(fsd, "FSD50K", "f-1", "animal_sound", "train", tmp_path / "f.wav", "uploader-a")
    _write_manifest(esc, "ESC-50", "e-1", "impact_sound", "validation", tmp_path / "e.wav", "src-1")
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    output = tmp_path / "combined.json"
    summary = merge_manifests(fsd, esc, musan, output, audit_report=audit)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert summary["records"] == 3
    assert {item["source_dataset"] for item in payload["records"]} == {"FSD50K", "ESC-50", "MUSAN"}
    assert all("::" in item["split_group"] for item in payload["records"])
    assert {item["split"] for item in payload["records"]} == {"train", "validation", "test"}


def test_merge_quarantines_entire_conflicting_hash_group(tmp_path):
    """Exclude every record for byte-identical audio when source labels conflict."""
    shared = tmp_path / "shared.wav"
    fsd, esc, musan = _make_three_source_manifests(
        tmp_path,
        shared_audio=shared,
        shared_labels=("human_vocalization", "animal_sound"),
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    output = tmp_path / "combined.json"

    summary = merge_manifests(fsd, esc, musan, output, audit_report=audit)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert summary["records"] == 1
    assert summary["conflicting_hash_groups_quarantined"] == 1
    assert summary["records_quarantined"] == 2
    assert [record["record_id"] for record in payload["records"]] == ["m-1"]
    conflict = payload["quarantined_conflicts"][0]
    assert conflict["labels"] == ["animal_sound", "human_vocalization"]
    assert {item["record_id"] for item in conflict["records"]} == {"f-1", "e-1"}


def test_merge_deduplicates_same_label_and_split_deterministically(tmp_path):
    """Keep one stable representative for same-label, same-split duplicate audio."""
    shared = tmp_path / "shared.wav"
    fsd, esc, musan = _make_three_source_manifests(
        tmp_path,
        shared_audio=shared,
        shared_labels=("animal_sound", "animal_sound"),
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    output = tmp_path / "combined.json"

    summary = merge_manifests(fsd, esc, musan, output, audit_report=audit)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert summary["records"] == 2
    assert summary["duplicates_removed"] == 1
    retained = next(record for record in payload["records"] if record["record_id"] != "m-1")
    assert retained["record_id"] == "e-1"  # ESC-50 sorts before FSD50K.
    assert payload["duplicates"][0]["duplicate_of"] == "e-1"


def test_merge_still_rejects_same_label_audio_crossing_splits(tmp_path):
    """Never allow byte-identical audio to leak between dataset partitions."""
    shared = tmp_path / "shared.wav"
    fsd, esc, musan = _make_three_source_manifests(
        tmp_path,
        shared_audio=shared,
        shared_labels=("animal_sound", "animal_sound"),
        shared_splits=("train", "test"),
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "ok"}), encoding="utf-8")

    with pytest.raises(ValueError, match="crosses splits"):
        merge_manifests(fsd, esc, musan, tmp_path / "out.json", audit_report=audit)


def test_merge_refuses_non_clean_license_audit(tmp_path):
    """Do not create a merged training manifest while any source audit fails."""
    manifests = []
    for source in ("FSD50K", "ESC-50", "MUSAN"):
        manifest = tmp_path / f"{source}.json"
        _write_manifest(
            manifest, source, f"{source}-1", "animal_sound", "train",
            tmp_path / f"{source}.wav", "g1",
        )
        manifests.append(manifest)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="License audit is not clean"):
        merge_manifests(*manifests, tmp_path / "out.json", audit_report=audit)


def test_merge_quarantine_does_not_mutate_source_manifests(tmp_path):
    """Preserve original input manifests byte-for-byte when quarantining conflicts."""
    shared = tmp_path / "shared.wav"
    fsd, esc, musan = _make_three_source_manifests(
        tmp_path,
        shared_audio=shared,
        shared_labels=("human_vocalization", "animal_sound"),
    )
    before = [path.read_bytes() for path in (fsd, esc, musan)]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "ok"}), encoding="utf-8")

    merge_manifests(fsd, esc, musan, tmp_path / "out.json", audit_report=audit)

    assert [path.read_bytes() for path in (fsd, esc, musan)] == before

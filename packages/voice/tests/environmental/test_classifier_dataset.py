"""Tests for reviewed dataset loading, log-Mel extraction, and group splitting."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.environmental.dataset import load_reviewed_records
from caevris_voice.environmental.features import LogMelConfig, extract_log_mel
from caevris_voice.environmental.build_dataset import _group_splits, build_feature_dataset


def _write_wav(path, audio, sample_rate=16000):
    """Write normalized mono PCM16 test audio."""
    pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def test_log_mel_has_expected_fixed_shape():
    """Feature extraction should return 64 Mel bins and fixed time frames."""
    config = LogMelConfig()
    result = extract_log_mel(np.zeros(16000, dtype=np.float32), config)
    assert result.shape == (198, 64)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()


def test_log_mel_rejects_invalid_audio():
    """Feature extraction should reject NaN input."""
    with pytest.raises(ValueError):
        extract_log_mel(np.array([np.nan], dtype=np.float32))


def test_review_loader_excludes_unreviewed_and_resolves_audio(tmp_path):
    """Only confirmed labels should enter the training dataset."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "clip.wav", np.zeros(32000, dtype=np.float32))
    manifest = {
        "schema_version": 3,
        "source_session_id": "session-a",
        "sample_rate": 16000,
        "events": [
            {
                "event_id": "confirmed",
                "label": "human_speech",
                "review_status": "confirmed_by_user",
                "clip_path": "audio/clip.wav",
                "sample_rate": 16000,
            },
            {
                "event_id": "pending",
                "label": "unreviewed_background",
                "review_status": "unreviewed",
                "clip_path": "audio/clip.wav",
                "sample_rate": 16000,
            },
        ],
    }
    path = tmp_path / "review_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    records = load_reviewed_records(path)
    assert len(records) == 1
    assert records[0].record_id == "confirmed"
    assert records[0].split_group == "session-a"


def test_group_splits_never_split_one_group():
    """Every recording group must map to exactly one partition."""
    mapping = _group_splits(["a", "a", "b", "c", "d", "e"], seed=7)
    assert mapping["a"] in {"train", "validation", "test"}
    assert len(mapping) == 5


def test_group_splits_leave_small_dataset_unassigned():
    """A single pilot session must not be split into fake partitions."""
    mapping = _group_splits(["same-session"] * 10, seed=42)
    assert mapping == {"same-session": "unassigned"}


def test_feature_builder_combines_external_and_local_splits(tmp_path):
    """Preserve external splits while assigning local sessions independently."""
    external_audio = tmp_path / "external.wav"
    local_audio = tmp_path / "local.wav"
    _write_wav(external_audio, np.zeros(32000, dtype=np.float32))
    _write_wav(local_audio, np.zeros(32000, dtype=np.float32))

    external_manifest = tmp_path / "external" / "manifest.json"
    external_manifest.parent.mkdir()
    external_manifest.write_text(json.dumps({
        "schema_version": 2,
        "source_dataset": "FSD50K",
        "records": [
            {
                "record_id": f"external-{split}",
                "label": "animal_sound",
                "audio_path": str(external_audio),
                "sample_rate": 16000,
                "session_id": "FSD50K-dev",
                "split_group": f"uploader-{split}",
                "split": split,
                "review_status": "confirmed_by_dataset",
                "source_dataset": "FSD50K",
                "license": "CC-BY",
            }
            for split in ("train", "validation", "test")
        ],
    }), encoding="utf-8")

    local_manifest = tmp_path / "local" / "dataset_manifest.json"
    local_manifest.parent.mkdir()
    local_manifest.write_text(json.dumps({
        "schema_version": 3,
        "source_session_id": "local-session-a",
        "sample_rate": 16000,
        "events": [{
            "event_id": "local-background",
            "label": "background_noise",
            "review_status": "confirmed_by_user",
            "clip_path": str(local_audio),
            "sample_rate": 16000,
        }],
    }), encoding="utf-8")

    output = tmp_path / "features"
    result = build_feature_dataset([external_manifest, local_manifest], output)
    payload = json.loads((output / "feature_manifest.json").read_text(encoding="utf-8"))

    assert result["records"] == 4
    external = [item for item in payload["records"] if item["source_dataset"] == "FSD50K"]
    local = [item for item in payload["records"] if item["label"] == "background_noise"]
    assert {item["split"] for item in external} == {"train", "validation", "test"}
    assert len(local) == 1
    assert local[0]["split"] == "unassigned"
    assert payload["split_counts"]["unassigned"] == 1


def test_feature_builder_rejects_conflicting_explicit_group_splits(tmp_path):
    """Reject one source group assigned to more than one explicit partition."""
    from caevris_voice.environmental.build_dataset import _resolve_group_splits
    from caevris_voice.environmental.dataset import AudioRecord

    records = [
        AudioRecord("a", "animal_sound", tmp_path / "a.wav", 16000, "s", "same", split="train"),
        AudioRecord("b", "animal_sound", tmp_path / "b.wav", 16000, "s", "same", split="test"),
    ]
    with pytest.raises(ValueError, match="Split leakage"):
        _resolve_group_splits(records, 42)


def test_feature_builder_keeps_local_groups_whole():
    """Local clips from the same session always receive the same split."""
    from caevris_voice.environmental.build_dataset import _resolve_group_splits
    from caevris_voice.environmental.dataset import AudioRecord
    from pathlib import Path

    records = [
        AudioRecord(f"r-{group}", "background_noise", Path(f"{group}.wav"),
                    16000, group, group)
        for group in ("session-a", "session-a", "session-b", "session-c")
    ]
    splits = _resolve_group_splits(records, 42)
    assert splits["session-a"] in {"train", "validation", "test"}
    assert len(splits) == 3

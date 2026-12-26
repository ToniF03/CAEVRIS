"""Tests for reviewed dataset loading, log-Mel extraction, and group splitting."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.environmental.dataset import load_reviewed_records
from caevris_voice.environmental.features import LogMelConfig, extract_log_mel
from caevris_voice.environmental.build_dataset import _group_splits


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

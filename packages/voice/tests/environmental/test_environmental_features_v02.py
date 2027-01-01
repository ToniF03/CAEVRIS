"""Tests for V0.2 environmental Log-Mel feature extraction and auditing."""
from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from caevris_voice.environmental.features_dataset import (
    FEATURE_SHAPE,
    audit_features,
    build_features,
    center_window,
    load_pcm_wav,
)


def write_wav(path: Path, samples: np.ndarray) -> str:
    """Write a mono PCM16 WAV fixture and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(np.clip(samples, -1.0, 1.0) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(pcm.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_center_window_crops_long_audio():
    """Center crop exactly two seconds from a longer signal."""
    audio = np.arange(48000, dtype=np.float32) / 48000
    window, start, valid = center_window(audio)
    assert window.shape == (32000,)
    assert start == 8000
    assert valid == 32000
    np.testing.assert_array_equal(window, audio[8000:40000])


def test_center_window_pads_short_audio():
    """Symmetrically zero-pad a one-second signal."""
    window, start, valid = center_window(np.ones(16000, dtype=np.float32))
    assert window.shape == (32000,)
    assert (start, valid) == (-8000, 16000)
    assert np.count_nonzero(window[:8000]) == 0
    assert np.count_nonzero(window[8000:24000]) == 16000
    assert np.count_nonzero(window[24000:]) == 0


def test_load_pcm_wav_decodes_float_mono(tmp_path):
    """Decode PCM16 audio to finite mono float32."""
    path = tmp_path / "tone.wav"
    samples = np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000)
    write_wav(path, samples)
    audio, rate = load_pcm_wav(path)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert rate == 16000 and audio.size == 16000
    assert np.all(np.isfinite(audio))


def test_build_and_audit_small_feature_dataset(tmp_path):
    """Build features and validate their shape, hashes, and metadata.

    Each split gets a distinct source recording so the fixture does not
    introduce source-audio hash leakage between train, validation, and test.
    """
    source_manifest = tmp_path / "dataset_manifest.json"

    frequencies = {
        "train": 330,
        "validation": 440,
        "test": 550,
    }
    records = []

    for split, frequency in frequencies.items():
        source_audio = tmp_path / f"source_{split}.wav"
        samples = np.sin(
            np.arange(32000) * 2 * np.pi * frequency / 16000
        )
        digest = write_wav(source_audio, samples)

        records.append({
            "record_id": f"sample-{split}",
            "label": "animal_sound",
            "split": split,
            "split_group": f"group-{split}",
            "source_dataset": "TEST",
            "source_audio_sha256": digest,
            "audio_path": str(source_audio),
            "license": "CC0",
        })

    source_manifest.write_text(
        json.dumps({
            "taxonomy": ["animal_sound"],
            "records": records,
        }),
        encoding="utf-8",
    )

    result = build_features(source_manifest, tmp_path / "features")
    assert result["features_written"] == 3 and result["failed"] == 0

    manifest = tmp_path / "features" / "feature_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    feature = np.load(
        tmp_path / "features" / data["records"][0]["feature_path"],
        allow_pickle=False,
    )
    assert feature.shape == FEATURE_SHAPE and feature.dtype == np.float32

    report = audit_features(manifest)
    assert report["status"] == "ok" and report["valid_records"] == 3


def test_audit_detects_tampered_feature_hash(tmp_path):
    """Detect modified feature files through the stored SHA-256 digest."""
    root = tmp_path / "features"
    root.mkdir()
    feature = root / "sample.npy"
    np.save(feature, np.zeros(FEATURE_SHAPE, dtype=np.float32))
    manifest = root / "feature_manifest.json"
    manifest.write_text(json.dumps({"taxonomy": ["animal_sound"], "records": [{
        "record_id": "sample", "feature_path": "sample.npy", "feature_sha256": "0" * 64,
        "label": "animal_sound", "split": "train", "split_group": "group",
    }]}), encoding="utf-8")
    report = audit_features(manifest)
    assert report["status"] == "failed" and report["error_count"] >= 1
    assert any("SHA-256 mismatch" in item["error"] for item in report["errors"])


@pytest.mark.parametrize("audio", [
    np.array([], dtype=np.float32),
    np.zeros((10, 2), dtype=np.float32),
])
def test_center_window_rejects_invalid_audio(audio):
    """Reject empty and multichannel arrays at the mono window boundary."""
    with pytest.raises(ValueError):
        center_window(audio)

"""Tests for exporting manually marked cat hard-negative clips."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.pipeline.cat_export import export_confirmed_cat_events


def write_test_wav(path, audio, sample_rate=16_000):
    """Write a mono PCM16 test signal to a WAV file."""
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def test_exporter_creates_cat_clip_and_review_metadata(tmp_path) -> None:
    """Export the marked interval with context and a non-speech sidecar."""
    session = tmp_path / "cat_session"
    session.mkdir()
    audio = np.zeros(32_000, dtype=np.float32)
    write_test_wav(session / "audio.wav", audio)
    manifest = {
        "cat_audible_confirmed": True,
        "audio": {"path": "audio.wav"},
        "phase_markers": [
            {"phase": "cat_vocalization_01", "sample_index": 8_000},
            {"phase": "background_after_cat_01", "sample_index": 16_000},
        ],
    }
    (session / "session.json").write_text(json.dumps(manifest), encoding="utf-8")

    output = tmp_path / "exported"
    paths = export_confirmed_cat_events(session, output, context_seconds=0.25)
    assert len(paths) == 1
    with wave.open(str(paths[0]), "rb") as wav_file:
        assert wav_file.getnframes() == 16_000
    metadata = json.loads(paths[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["label"] == "non_speech"
    assert metadata["subcategory"] == "cat_vocalization"
    assert metadata["requires_human_audio_review"] is True


def test_exporter_rejects_unconfirmed_cat_audio(tmp_path) -> None:
    """Require explicit confirmation before creating supervised hard negatives."""
    session = tmp_path / "cat_session"
    session.mkdir()
    write_test_wav(session / "audio.wav", np.zeros(16_000, dtype=np.float32))
    manifest = {
        "cat_audible_confirmed": False,
        "audio": {"path": "audio.wav"},
        "phase_markers": [
            {"phase": "cat_vocalization_01", "sample_index": 100},
            {"phase": "background_after_cat_01", "sample_index": 1_000},
        ],
    }
    (session / "session.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not confirmed"):
        export_confirmed_cat_events(session, tmp_path / "exported")

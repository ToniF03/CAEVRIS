"""Tests for environment-event proposals and review-package export."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.environmental.events import (
    EventDetectionConfig,
    detect_audio_events,
    export_review_package,
)


def test_detect_audio_events_finds_sustained_level_change() -> None:
    """Find a sustained sound while ignoring a short isolated transient."""
    sample_rate = 16000
    rng = np.random.default_rng(7)
    audio = rng.normal(0.0, 0.0001, sample_rate * 4).astype(np.float32)
    start = sample_rate
    end = sample_rate * 2
    audio[start:end] += 0.03 * np.sin(
        2 * np.pi * 440 * np.arange(end - start) / sample_rate
    )
    events = detect_audio_events(audio, sample_rate)
    assert events
    assert events[0].start_sample <= start
    assert events[0].end_sample >= end - 320


def test_export_review_package_writes_events_background_and_manifest(tmp_path) -> None:
    """Write review clips and preserve provisional labels in the manifest."""
    sample_rate = 16000
    audio = np.zeros(sample_rate * 8, dtype=np.float32)
    audio[sample_rate * 2:sample_rate * 3] = 0.1
    wav_path = tmp_path / "source.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes((audio * 32767).astype("<i2").tobytes())

    output = tmp_path / "review"
    result = export_review_package(
        wav_path,
        output,
        EventDetectionConfig(random_background_clips=2, random_seed=2),
    )
    assert result["events"] >= 1
    assert result["background"] == 2
    manifest = json.loads((output / "review_manifest.json").read_text(encoding="utf-8"))
    assert all(item["label"] == "unreviewed" for item in manifest["events"] if item["event_id"].startswith("event-"))
    assert len(list((output / "events").glob("*.wav"))) >= 1
    assert len(list((output / "background").glob("*.wav"))) == 2


@pytest.mark.parametrize("bad_rate", [0, -16000])
def test_detector_rejects_invalid_sample_rate(bad_rate: int) -> None:
    """Reject non-positive sample rates."""
    with pytest.raises(ValueError, match="sample_rate"):
        detect_audio_events(np.zeros(100, dtype=np.float32), bad_rate)

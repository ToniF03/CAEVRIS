"""Tests for V0.2 environmental event proposals and review export."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.environmental.events import (
    EventDetectionConfig,
    detect_audio_events,
    extract_frame_features,
    export_review_package,
)


def test_detect_audio_events_finds_sustained_level_change() -> None:
    """Find sustained energy while rejecting a short isolated transient."""
    sample_rate = 16000
    rng = np.random.default_rng(7)
    audio = rng.normal(0.0, 0.0001, sample_rate * 4).astype(np.float32)
    start, end = sample_rate, sample_rate * 2
    audio[start:end] += 0.03 * np.sin(
        2 * np.pi * 440 * np.arange(end - start) / sample_rate
    )
    events = detect_audio_events(audio, sample_rate)
    assert events
    assert events[0].start_sample <= start
    assert events[0].end_sample >= end - 320
    assert "energy_above_adaptive_threshold" in events[0].proposal_reason


def test_spectral_flux_detects_quiet_spectral_change() -> None:
    """Propose a quiet, abrupt spectral change even below the RMS threshold."""
    sample_rate = 16000
    rng = np.random.default_rng(4)
    audio = rng.normal(0.0, 0.00003, sample_rate * 3).astype(np.float32)
    start, end = sample_rate, sample_rate + 6000
    t = np.arange(end - start) / sample_rate
    audio[start:end] += 0.0008 * (
        np.sin(2 * np.pi * 900 * t) + 0.5 * np.sin(2 * np.pi * 2400 * t)
    )
    config = EventDetectionConfig(
        absolute_threshold_dbfs=-45.0,
        noise_margin_db=30.0,
        spectral_flux_percentile=90.0,
        spectral_flux_multiplier=1.1,
        merge_gap_seconds=0.08,
    )
    events = detect_audio_events(audio, sample_rate, config)
    assert any("spectral_change" in event.proposal_reason for event in events)


def test_extract_frame_features_returns_finite_measurements() -> None:
    """Return finite RMS and spectral measurements for each complete frame."""
    sample_rate = 16000
    audio = np.sin(2 * np.pi * 440 * np.arange(sample_rate) / sample_rate).astype(np.float32)
    features, starts = extract_frame_features(audio, sample_rate)
    assert features
    assert len(features) == len(starts)
    assert all(np.isfinite(item.rms_dbfs) for item in features)
    assert all(0.0 <= item.spectral_flatness <= 1.0 for item in features)
    assert all(item.spectral_centroid_hz >= 0.0 for item in features)


def test_export_review_package_marks_all_proposals_for_manual_review(tmp_path) -> None:
    """Export event and background WAVs with explicit V0.2 provenance."""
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
        wav_path, output,
        EventDetectionConfig(random_background_clips=2, random_seed=2),
    )
    assert result["events"] >= 1
    assert result["background"] == 2
    manifest = json.loads((output / "review_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 3
    assert manifest["detector_version"] == "environmental-v0.3"
    assert len(manifest["source_sha256"]) == 64
    event = next(item for item in manifest["events"] if item["event_id"].startswith("event-"))
    assert event["review_status"] == "unreviewed"
    assert event["source_session_id"] == manifest["source_session_id"]
    assert "median_spectral_centroid_hz" in event
    assert "median_spectral_flatness" in event
    assert "peak_spectral_flux" in event
    assert all(item["review_required"] for item in manifest["events"])


@pytest.mark.parametrize("bad_rate", [0, -16000])
def test_detector_rejects_invalid_sample_rate(bad_rate: int) -> None:
    """Reject non-positive sample rates."""
    with pytest.raises(ValueError, match="sample_rate"):
        detect_audio_events(np.zeros(100, dtype=np.float32), bad_rate)


def test_detector_rejects_invalid_audio() -> None:
    """Reject malformed or non-finite audio arrays."""
    with pytest.raises(ValueError, match="audio"):
        detect_audio_events(np.array([0.0, np.nan]), 16000)


def test_overlapping_review_windows_are_merged() -> None:
    """Merge nearby detections when their expanded review clips overlap."""
    sample_rate = 16000
    rng = np.random.default_rng(11)
    audio = rng.normal(0.0, 0.00005, sample_rate * 5).astype(np.float32)
    tone = 0.03 * np.sin(2 * np.pi * 440 * np.arange(2400) / sample_rate)
    audio[sample_rate:sample_rate + 2400] += tone
    audio[2 * sample_rate:2 * sample_rate + 2400] += tone
    events = detect_audio_events(audio, sample_rate)
    assert len(events) == 1
    assert events[0].start_sample < sample_rate + 100
    assert events[0].end_sample > 2 * sample_rate


def test_export_manifest_keeps_source_timeline(tmp_path) -> None:
    """Store source identity and sample-aligned timestamps for review clips."""
    sample_rate = 16000
    audio = np.zeros(sample_rate * 4, dtype=np.float32)
    audio[sample_rate:sample_rate * 2] = 0.08
    wav_path = tmp_path / "source.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes((audio * 32767).astype("<i2").tobytes())
    output = tmp_path / "review"
    export_review_package(wav_path, output, EventDetectionConfig(random_background_clips=0))
    manifest = json.loads((output / "review_manifest.json").read_text(encoding="utf-8"))
    event = next(item for item in manifest["events"] if item["event_id"].startswith("event-"))
    assert event["source_start_seconds"] == pytest.approx(event["start_sample"] / sample_rate)
    assert event["source_end_seconds"] == pytest.approx(event["end_sample"] / sample_rate)

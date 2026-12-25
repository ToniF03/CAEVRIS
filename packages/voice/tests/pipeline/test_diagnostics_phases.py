"""Tests for phase-aware JSONL VAD diagnostics."""

import json

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.feature_activity import FeatureVADFrameDiagnostic
from caevris_voice.pipeline.diagnostics import VADDiagnosticsWriter


def make_diagnostic() -> FeatureVADFrameDiagnostic:
    """Create a minimal representative frame record for serialization tests."""
    return FeatureVADFrameDiagnostic(
        rms_dbfs=-50.0,
        zcr=0.1,
        spectral_centroid_hz=900.0,
        spectral_flatness=0.1,
        spectral_flux=0.01,
        energy_candidate=False,
        whisper_candidate=False,
        candidate=False,
        hold_candidate=False,
        state=ActivityState.IDLE,
        speech_candidate=False,
        speech_active=False,
        speech_segment_active=False,
        speech_endpointing=False,
        speech_started=False,
        speech_ended=False,
    )


def test_phase_markers_and_frame_records_are_synchronized(tmp_path):
    """Label frame records and preserve explicit phase boundary markers."""
    path = tmp_path / "vad.jsonl"
    with VADDiagnosticsWriter(path) as writer:
        writer.set_phase("silence")
        writer.write(make_diagnostic(), 16000)
        writer.set_phase("cat_environment")
        writer.write(make_diagnostic(), 32000)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    frames = [item for item in records if item["record_type"] == "frame"]
    markers = [item for item in records if item["record_type"] == "phase_marker"]
    assert [item["phase"] for item in frames] == ["silence", "cat_environment"]
    assert [item["sample_index"] for item in frames] == [16000, 32000]
    assert [item["phase"] for item in markers] == ["silence", "cat_environment"]
    assert [item["frame_index"] for item in frames] == [0, 1]


def test_writer_records_pipeline_event_payload(tmp_path):
    """Persist calibration metadata and overrun details as event records."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Calibration:
        """Represent a tiny calibration payload for this serialization test."""
        noise_floor_dbfs: float

    path = tmp_path / "events.jsonl"
    with VADDiagnosticsWriter(path) as writer:
        writer.write_event("calibration_completed", Calibration(-92.5))
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["record_type"] == "pipeline_event"
    assert record["payload"]["noise_floor_dbfs"] == -92.5

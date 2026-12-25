"""Tests for structured VAD diagnostic output."""

import json

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.feature_activity import FeatureVADFrameDiagnostic
from caevris_voice.pipeline.diagnostics import VADDiagnosticsWriter


def make_diagnostic() -> FeatureVADFrameDiagnostic:
    """Build a representative immutable frame diagnostic."""
    return FeatureVADFrameDiagnostic(
        rms_dbfs=-42.0,
        zcr=0.12,
        spectral_centroid_hz=1350.0,
        spectral_flatness=0.08,
        spectral_flux=0.03,
        energy_candidate=True,
        whisper_candidate=False,
        candidate=True,
        hold_candidate=True,
        state=ActivityState.ACTIVE,
        speech_candidate=True,
        speech_active=True,
        speech_segment_active=True,
        speech_endpointing=False,
        speech_started=False,
        speech_ended=False,
    )


def test_writer_serializes_diagnostics_to_jsonl(tmp_path):
    """Write valid JSON Lines with stable frame indices and enum values."""
    path = tmp_path / "diagnostics" / "vad.jsonl"
    with VADDiagnosticsWriter(path) as writer:
        writer.write(make_diagnostic())
        writer.write(make_diagnostic())

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["frame_index"] == 0
    assert second["frame_index"] == 1
    assert first["state"] == ActivityState.ACTIVE.value
    assert first["spectral_centroid_hz"] == 1350.0


def test_writer_rejects_non_dataclass(tmp_path):
    """Reject unsupported diagnostic payloads instead of guessing fields."""
    import pytest

    with VADDiagnosticsWriter(tmp_path / "vad.jsonl") as writer:
        with pytest.raises(TypeError):
            writer.write({"rms_dbfs": -40})

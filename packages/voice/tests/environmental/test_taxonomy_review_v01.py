"""Tests for the local taxonomy audio-review workflow."""
import json
import pytest
from caevris_voice.environmental.taxonomy_review import load_review_records, save_decision, export_decisions_csv


def test_load_review_records_filters_original_labels(tmp_path):
    """Select records by source labels and preserve metadata."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [{
        "record_id": "r1", "audio_path": str(audio), "source_labels": ["Human_voice"],
        "label": "human_vocalization", "source_dataset": "FSD50K",
    }]}), encoding="utf-8")
    records = load_review_records(manifest, {"Human_voice"})
    assert len(records) == 1 and records[0]["record_id"] == "r1"


def test_save_and_export_decisions(tmp_path):
    """Persist decisions and export them to CSV."""
    path = tmp_path / "decisions.json"
    save_decision(path, "r1", "REMAP", ["human_speech"], "Speech is audible")
    save_decision(path, "r2", "KEEP", [], "Keep mapping")
    output = tmp_path / "decisions.csv"
    assert export_decisions_csv(path, output) == 2
    assert "human_speech" in output.read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("decision,labels", [
    ("REMAP", []), ("REMAP", ["not_a_class"]), ("MULTI_LABEL", ["animal_sound"]),
])
def test_invalid_decisions_are_rejected(tmp_path, decision, labels):
    """Reject invalid or incomplete class selections."""
    with pytest.raises(ValueError):
        save_decision(tmp_path / "decisions.json", "r1", decision, labels, "")

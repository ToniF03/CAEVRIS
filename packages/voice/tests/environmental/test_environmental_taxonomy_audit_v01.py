"""Tests for the non-destructive environmental taxonomy audit."""
from __future__ import annotations

import csv
import json

from caevris_voice.environmental.taxonomy_audit import audit_taxonomy


def _write_records(path, rows):
    """Write minimal source-label diagnostic rows for a test."""
    fields = [
        "record_id", "true_label", "predicted_label", "correct", "source_labels",
        "source_dataset", "source_subsource",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_detects_ambiguous_mapping_without_auto_remapping(tmp_path):
    """Flag a source tag associated with two supported classes, preserving the input."""
    source = tmp_path / "records.csv"
    _write_records(source, [
        {"record_id": "a", "true_label": "mechanical_sound",
         "predicted_label": "mechanical_sound", "correct": "True",
         "source_labels": '["Alarm", "Engine"]', "source_dataset": "FSD50K",
         "source_subsource": "UNKNOWN"},
        {"record_id": "b", "true_label": "environmental_sound",
         "predicted_label": "mechanical_sound", "correct": "False",
         "source_labels": '["Alarm"]', "source_dataset": "FSD50K",
         "source_subsource": "UNKNOWN"},
        {"record_id": "c", "true_label": "environmental_sound",
         "predicted_label": "environmental_sound", "correct": "True",
         "source_labels": '["Alarm"]', "source_dataset": "FSD50K",
         "source_subsource": "UNKNOWN"},
    ])
    result = audit_taxonomy(
        source, tmp_path / "out", min_support=1,
        ambiguity_min_count=1, ambiguity_min_share=0.25,
    )
    assert result["status"] == "ok"
    assert result["ambiguous_mapping_count"] == 1
    with (tmp_path / "out/taxonomy_review_queue.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        review = list(csv.DictReader(stream))
    assert review[0]["source_label"] == "Alarm"
    assert "maps_to_multiple_classes" in review[0]["audit_flags"]


def test_duplicate_source_tags_count_once_per_record(tmp_path):
    """Do not inflate support when a source tag is repeated within one recording."""
    source = tmp_path / "records.csv"
    _write_records(source, [{
        "record_id": "a", "true_label": "animal_sound",
        "predicted_label": "animal_sound", "correct": "True",
        "source_labels": '["Dog", "Dog"]', "source_dataset": "FSD50K",
        "source_subsource": "UNKNOWN",
    }])
    audit_taxonomy(source, tmp_path / "out", min_support=1)
    with (tmp_path / "out/taxonomy_label_audit.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["source_label"] == "Dog"
    assert int(rows[0]["samples"]) == 1


def test_rejects_duplicate_record_ids(tmp_path):
    """Reject duplicate input rows rather than silently double-counting them."""
    source = tmp_path / "records.csv"
    row = {
        "record_id": "a", "true_label": "animal_sound",
        "predicted_label": "animal_sound", "correct": "True",
        "source_labels": '["Dog"]', "source_dataset": "FSD50K",
        "source_subsource": "UNKNOWN",
    }
    _write_records(source, [row, row])
    try:
        audit_taxonomy(source, tmp_path / "out")
    except ValueError as exc:
        assert "Duplicate record_id" in str(exc)
    else:
        raise AssertionError("Expected duplicate record IDs to be rejected.")

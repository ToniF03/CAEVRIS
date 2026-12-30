"""Tests for one-record-per-row source-label diagnostics."""
from __future__ import annotations

import csv
import json

from caevris_voice.environmental.source_label_records import build_source_label_records


def test_records_are_joined_once_and_labels_are_deduplicated(tmp_path):
    """Keep one row per prediction even when the source has multiple labels."""
    predictions = tmp_path / "predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "record_id", "true_label", "predicted_label", "correct",
            "top1_probability", "feature_path",
        ])
        writer.writeheader()
        writer.writerow({
            "record_id": "r1", "true_label": "mechanical_sound",
            "predicted_label": "environmental_sound", "correct": "False",
            "top1_probability": "0.8", "feature_path": "r1.npy",
        })
        writer.writerow({
            "record_id": "r2", "true_label": "animal_sound",
            "predicted_label": "animal_sound", "correct": "True",
            "top1_probability": "0.9", "feature_path": "r2.npy",
        })

    source = tmp_path / "source.json"
    source.write_text(json.dumps({"records": [
        {"record_id": "r1", "source_dataset": "FSD50K",
         "source_labels": ["Engine", "Vehicle", "Engine"]},
        {"record_id": "r2", "source_dataset": "FSD50K",
         "source_labels": ["Dog"]},
    ]}), encoding="utf-8")

    result = build_source_label_records(predictions, source, tmp_path / "out")
    assert result["records_joined"] == 2
    assert result["multi_label_records"] == 1

    with (tmp_path / "out/source_label_records.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert json.loads(rows[0]["source_labels"]) == ["Engine", "Vehicle"]

    with (tmp_path / "out/record_level_confusions.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        confusions = list(csv.DictReader(stream))
    mechanical_error = next(
        row for row in confusions
        if row["true_label"] == "mechanical_sound"
        and row["predicted_label"] == "environmental_sound"
    )
    assert int(mechanical_error["samples"]) == 1
    assert int(mechanical_error["errors"]) == 1


def test_missing_source_record_is_rejected(tmp_path):
    """Reject incomplete joins instead of silently losing prediction rows."""
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "record_id,true_label,predicted_label,correct\nr-missing,a,b,False\n",
        encoding="utf-8",
    )
    source = tmp_path / "source.json"
    source.write_text('{"records":[]}', encoding="utf-8")
    try:
        build_source_label_records(predictions, source, tmp_path / "out")
    except ValueError as exc:
        assert "missing 1 prediction records" in str(exc)
    else:
        raise AssertionError("Expected incomplete join to fail.")

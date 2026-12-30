
"""Tests for V0.5 environmental split generation."""
from __future__ import annotations

import json
from pathlib import Path

from caevris_voice.environmental.split_generation import create_split_generation


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON test manifest."""
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_musan_file_groups_split_and_fsd_groups_stay_fixed(tmp_path):
    """Split MUSAN per source file while preserving FSD50K uploader groups."""
    source_records = []
    feature_records = []

    for label in ("human_speech", "background_noise"):
        for index in range(30):
            record_id = f"{label}-{index}"
            source_records.append({
                "record_id": record_id,
                "source_dataset": "MUSAN",
                "source_subsource": (
                    "librivox"
                    if label == "human_speech"
                    else "free-sound"
                ),
                "source_dataset_id": f"source-{index}",
                "label": label,
                "split": "train",
                "split_group": f"old-{label}",
                "source_audio_sha256": f"hash-{label}-{index}",
            })
            feature_records.append({
                "record_id": record_id,
                "label": label,
                "split": "train",
                "split_group": f"old-{label}",
                "feature_path": f"{record_id}.npy",
            })

    # FSD50K: two samples per uploader, one uploader per split.
    fsd_splits = ("train", "validation", "test")

    for index in range(6):
        record_id = f"fsd-{index}"
        split = fsd_splits[index // 2]

        source_records.append({
            "record_id": record_id,
            "source_dataset": "FSD50K",
            "label": "animal_sound",
            "split": split,
            "split_group": f"uploader-{index // 2}",
            "source_audio_sha256": f"fsd-hash-{index}",
        })
        feature_records.append({
            "record_id": record_id,
            "label": "animal_sound",
            "split": split,
            "split_group": f"uploader-{index // 2}",
            "feature_path": f"{record_id}.npy",
        })

    source_path = tmp_path / "source.json"
    feature_path = tmp_path / "feature.json"

    write_json(source_path, {"records": source_records})
    write_json(feature_path, {"records": feature_records})

    report = create_split_generation(
        source_path,
        feature_path,
        tmp_path / "out",
        seed=77,
    )

    assert report["status"] == "ok"
    assert report["musan_records_reassigned"] == 60
    assert report["leaking_group_count"] == 0
    assert report["leaking_hash_count"] == 0

    new_source = json.loads(
        (tmp_path / "out" / "dataset_manifest_v05.json").read_text(
            encoding="utf-8"
        )
    )

    fsd_records = [
        record
        for record in new_source["records"]
        if record["source_dataset"] == "FSD50K"
    ]

    assert {record["split"] for record in fsd_records} == {
        "train",
        "validation",
        "test",
    }

    assert len({
        record["split_group"]
        for record in fsd_records
    }) == 3

    # Each uploader must remain entirely within one split.
    for uploader in {
        record["split_group"]
        for record in fsd_records
    }:
        uploader_records = [
            record
            for record in fsd_records
            if record["split_group"] == uploader
        ]
        assert len({
            record["split"]
            for record in uploader_records
        }) == 1


def test_rejects_mismatched_manifests(tmp_path):
    """Reject feature manifests with different record IDs."""
    source_path = tmp_path / "source.json"
    feature_path = tmp_path / "feature.json"

    write_json(source_path, {
        "records": [{"record_id": "a"}]
    })
    write_json(feature_path, {
        "records": [{"record_id": "b"}]
    })

    try:
        create_split_generation(
            source_path,
            feature_path,
            tmp_path / "out",
        )
    except ValueError as exc:
        assert "record IDs differ" in str(exc)
    else:
        raise AssertionError(
            "Expected mismatched record IDs to fail."
        )

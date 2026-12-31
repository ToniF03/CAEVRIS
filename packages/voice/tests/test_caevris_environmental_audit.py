"""Tests for the automated environmental dataset audit."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from caevris_environmental_audit import analyze_dataset


def _manifest(records: list[dict]) -> dict:
    """Build a minimal manifest fixture."""
    return {"dataset_name": "fixture", "record_count": len(records), "records": records}


def _record(record_id: str, split: str = "train", group: str = "g1", digest: str = "abc") -> dict:
    """Build one valid minimal record fixture."""
    return {
        "record_id": record_id,
        "label": "mechanical_sound",
        "audio_path": "unused.wav",
        "split": split,
        "split_group": group,
        "source_dataset": "FSD50K",
        "source_audio_sha256": digest,
    }


def test_counts_and_clean_group() -> None:
    """Count classes and splits without reporting false leakage."""
    report = analyze_dataset(_manifest([
        _record("a", "train", "train-group", "hash-a"),
        _record("b", "validation", "val-group", "hash-b"),
    ]))
    assert report["manifest_record_count"] == 2
    assert report["split_counts"] == {"train": 1, "validation": 1}
    assert report["split_group_leakage_count"] == 0


def test_detects_split_group_leakage() -> None:
    """Flag one source recording group that crosses partitions."""
    report = analyze_dataset(_manifest([
        _record("a", "train", "same-group", "hash-a"),
        _record("b", "test", "same-group", "hash-b"),
    ]))
    assert report["split_group_leakage_count"] == 1
    assert any(issue["code"] == "SPLIT_GROUP_LEAKAGE" for issue in report["issues"])


def test_detects_duplicate_hash_across_splits() -> None:
    """Flag identical audio hashes that appear in different partitions."""
    report = analyze_dataset(_manifest([
        _record("a", "train", "g1", "same-hash"),
        _record("b", "test", "g2", "same-hash"),
    ]))
    assert report["cross_split_duplicate_hash_count"] == 1
    assert any(issue["code"] == "DUPLICATE_AUDIO_CROSSES_SPLITS" for issue in report["issues"])


def test_detects_duplicate_record_id() -> None:
    """Flag repeated record identifiers."""
    report = analyze_dataset(_manifest([
        _record("a", "train", "g1", "hash-a"),
        _record("a", "train", "g2", "hash-b"),
    ]))
    assert any(issue["code"] == "DUPLICATE_RECORD_ID" for issue in report["issues"])


def test_compares_review_decisions_without_mutating_manifest() -> None:
    """Report review conflicts while preserving source records."""
    manifest = _manifest([_record("a", "train", "g1", "hash-a")])
    decisions = {
        "a": {"decision": "REMAP", "mapped_labels": ["human_vocalization"]},
        "missing": {"decision": "KEEP", "mapped_labels": ["animal_sound"]},
    }
    report = analyze_dataset(manifest, decisions)
    assert report["review_decisions"]["reviewed_records_found_in_manifest"] == 1
    assert report["review_decisions"]["reviewed_records_missing_from_manifest"] == ["missing"]
    assert manifest["records"][0]["label"] == "mechanical_sound"
    assert report["review_decisions"]["decision_manifest_conflicts"][0]["record_id"] == "a"

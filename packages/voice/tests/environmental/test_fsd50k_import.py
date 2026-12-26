"""Tests for the conservative FSD50K import and license policy."""

import csv
import json
import wave

import numpy as np
import pytest

from caevris_voice.environmental.dataset import VALID_LABELS, load_reviewed_records
from caevris_voice.environmental.fsd50k import import_fsd50k, _normalize_license
from caevris_voice.environmental.build_dataset import build_feature_dataset


def _write_wav(path, sample_rate=44100):
    """Write a short valid mono PCM16 WAV file for importer tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.zeros(sample_rate // 5, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(audio.tobytes())


def _write_csv(path, rows):
    """Write a minimal FSD50K-style ground-truth CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fname", "labels", "split"])
        writer.writeheader()
        writer.writerows(rows)


def _make_fake_fsd_root(root):
    """Create three clips across official train, validation, and eval splits."""
    gt = root / "FSD50K.ground_truth"
    meta = root / "FSD50K.metadata"
    dev_audio = root / "FSD50K.dev_audio"
    eval_audio = root / "FSD50K.eval_audio"
    _write_csv(gt / "dev.csv", [
        {"fname": "101", "labels": "Engine,Vehicle", "split": "train"},
        {"fname": "102", "labels": "Rain", "split": "val"},
        {"fname": "103", "labels": "Laughter", "split": "train"},
        {"fname": "104", "labels": "Dog,Music", "split": "train"},
    ])
    _write_csv(gt / "eval.csv", [
        {"fname": "201", "labels": "Knock", "split": ""},
    ])
    meta.mkdir(parents=True, exist_ok=True)
    dev_meta = {
        "101": {"license": "Attribution", "uploader": "user-a", "title": "engine"},
        "102": {"license": "Creative Commons 0", "uploader": "user-b", "title": "rain"},
        "103": {"license": "Attribution Noncommercial", "uploader": "user-c"},
        "104": {"license": "Attribution", "uploader": "user-d"},
    }
    eval_meta = {"201": {"license": "Attribution", "uploader": "user-e", "title": "knock"}}
    (meta / "dev_clips_info_FSD50K.json").write_text(json.dumps(dev_meta), encoding="utf-8")
    (meta / "eval_clips_info_FSD50K.json").write_text(json.dumps(eval_meta), encoding="utf-8")
    for file_id in ("101", "102", "103", "104"):
        _write_wav(dev_audio / f"{file_id}.wav")
    _write_wav(eval_audio / "201.wav")
    return root


def test_license_policy_accepts_only_cc0_and_cc_by():
    """Accept labels and official URLs for CC0/CC-BY, rejecting other terms."""
    assert _normalize_license("CC0") == "CC0"
    assert _normalize_license("Attribution") == "CC-BY"
    assert _normalize_license("http://creativecommons.org/licenses/by/3.0/") == "CC-BY"
    assert _normalize_license("https://creativecommons.org/licenses/by/4.0/") == "CC-BY"
    assert _normalize_license("https://creativecommons.org/publicdomain/zero/1.0/") == "CC0"
    assert _normalize_license("http://creativecommons.org/licenses/by-nc/3.0/") is None
    assert _normalize_license("http://creativecommons.org/licenses/by-sa/3.0/") is None
    assert _normalize_license("http://creativecommons.org/licenses/by-nd/3.0/") is None
    assert _normalize_license("Attribution Noncommercial") is None
    assert _normalize_license("Sampling+") is None
    assert _normalize_license("unknown") is None



def test_fsd50k_import_accepts_official_cc_by_license_url(tmp_path):
    """Import a clip whose metadata contains the official CC-BY 3.0 URL."""
    root = _make_fake_fsd_root(tmp_path / "FSD50K")
    meta_path = root / "FSD50K.metadata" / "dev_clips_info_FSD50K.json"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    data["101"]["license"] = "http://creativecommons.org/licenses/by/3.0/"
    meta_path.write_text(json.dumps(data), encoding="utf-8")
    summary = import_fsd50k(root, tmp_path / "manifest.json")
    assert summary["imported"] == 3
    assert summary["excluded_license"] == 1

def test_fsd50k_import_preserves_official_splits_and_skips_ambiguous(tmp_path):
    """Import only permitted clips and preserve the official split assignments."""
    root = _make_fake_fsd_root(tmp_path / "FSD50K")
    output = tmp_path / "normalized" / "manifest.json"
    summary = import_fsd50k(root, output)
    assert summary["imported"] == 3
    assert summary["excluded_license"] == 1
    assert summary["ambiguous"] == 1
    records = load_reviewed_records(output)
    assert {record.split for record in records} == {"train", "validation", "test"}
    assert all(record.license in {"CC0", "CC-BY"} for record in records)
    assert all(record.source_dataset == "FSD50K" for record in records)
    assert all(record.split_group.startswith("FSD50K-uploader-") for record in records)
    payload = json.loads(output.read_text(encoding="utf-8"))
    by_group = {}
    for item in payload["records"]:
        by_group.setdefault(item["split_group"], set()).add(item["split"])
        assert item["source_split"] in {"train", "validation", "test"}
    assert all(len(splits) == 1 for splits in by_group.values())



def test_fsd50k_reassigns_overlapping_uploader_entirely_to_test(tmp_path):
    """Keep all clips from an eval uploader in test, even when it also has dev clips."""
    root = _make_fake_fsd_root(tmp_path / "FSD50K")
    dev_meta_path = root / "FSD50K.metadata" / "dev_clips_info_FSD50K.json"
    eval_meta_path = root / "FSD50K.metadata" / "eval_clips_info_FSD50K.json"
    dev_meta = json.loads(dev_meta_path.read_text(encoding="utf-8"))
    eval_meta = json.loads(eval_meta_path.read_text(encoding="utf-8"))
    dev_meta["101"]["uploader"] = "shared-uploader"
    eval_meta["201"]["uploader"] = "shared-uploader"
    # Keep at least two other dev uploader groups so train and validation
    # can both be represented in this small synthetic fixture.
    dev_csv_path = root / "FSD50K.ground_truth" / "dev.csv"
    dev_csv = dev_csv_path.read_text(encoding="utf-8")
    dev_csv = dev_csv.replace("104,Dog,Music,train", "104,Dog,train")
    dev_csv_path.write_text(dev_csv, encoding="utf-8")
    dev_meta_path.write_text(json.dumps(dev_meta), encoding="utf-8")
    eval_meta_path.write_text(json.dumps(eval_meta), encoding="utf-8")

    output = tmp_path / "normalized" / "manifest.json"
    import_fsd50k(root, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    shared = [item for item in payload["records"] if item["uploader"] == "shared-uploader"]
    assert len(shared) == 2
    assert {item["split"] for item in shared} == {"test"}
    assert {item["source_split"] for item in shared} == {"train", "test"}

def test_fsd50k_import_rejects_missing_uploader_metadata(tmp_path):
    """Do not silently create weak split groups when uploader provenance is absent."""
    root = _make_fake_fsd_root(tmp_path / "FSD50K")
    meta_path = root / "FSD50K.metadata" / "dev_clips_info_FSD50K.json"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    data["101"].pop("uploader")
    meta_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="uploader metadata missing"):
        import_fsd50k(root, tmp_path / "out.json")


def test_feature_builder_resamples_fsd50k_and_keeps_official_splits(tmp_path):
    """Convert 44.1 kHz source audio to 16 kHz features without changing splits."""
    root = _make_fake_fsd_root(tmp_path / "FSD50K")
    manifest = tmp_path / "normalized" / "manifest.json"
    import_fsd50k(root, manifest)
    output = tmp_path / "features"
    summary = build_feature_dataset([manifest], output)
    payload = json.loads((output / "feature_manifest.json").read_text(encoding="utf-8"))
    assert summary["records"] == 3
    assert {item["split"] for item in payload["records"]} == {"train", "validation", "test"}
    assert all(item["feature_shape"] == [198, 64] for item in payload["records"])
    assert all(item["license"] in {"CC0", "CC-BY"} for item in payload["records"])


def test_taxonomy_contains_broad_classes_not_cat_specific_classes():
    """The supervised taxonomy should focus on general acoustic event groups."""
    assert VALID_LABELS == {
        "human_speech", "human_vocalization", "mechanical_sound", "impact_sound",
        "environmental_sound", "animal_sound", "music_sound", "background_noise",
    }
    assert "cat_meow" not in VALID_LABELS
    assert "unknown" not in VALID_LABELS

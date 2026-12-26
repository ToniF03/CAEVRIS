"""Import a license-filtered, coarse-label subset of the FSD50K dataset."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

from .dataset import VALID_LABELS

# Deliberately conservative exact-label mapping. Unmapped and cross-category
# multi-label clips are skipped rather than assigned a guessed target.
DEFAULT_CLASS_MAP: dict[str, str] = {
    "Laughter": "human_vocalization",
    "Crying": "human_vocalization",
    "Cough": "human_vocalization",
    "Sneeze": "human_vocalization",
    "Breathing": "human_vocalization",
    "Engine": "mechanical_sound",
    "Vehicle": "mechanical_sound",
    "Tools": "mechanical_sound",
    "Power_tool": "mechanical_sound",
    "Mechanisms": "mechanical_sound",
    "Mechanical_fan": "mechanical_sound",
    "Air_conditioning": "mechanical_sound",
    "Knock": "impact_sound",
    "Tap": "impact_sound",
    "Bang": "impact_sound",
    "Crack": "impact_sound",
    "Thump_and_thud": "impact_sound",
    "Smash_crash": "impact_sound",
    "Rain": "environmental_sound",
    "Wind": "environmental_sound",
    "Water": "environmental_sound",
    "Waves": "environmental_sound",
    "Thunder": "environmental_sound",
    "Fire": "environmental_sound",
    "Dog": "animal_sound",
    "Cat": "animal_sound",
    "Bird": "animal_sound",
    "Animal": "animal_sound",
    "Domestic_animals_and_pets": "animal_sound",
    "Wild_animals": "animal_sound",
    "Music": "music_sound",
    "Musical_instrument": "music_sound",
    "Singing": "music_sound",
    "Silence": "background_noise",
}


def _split_labels(value: str) -> list[str]:
    """Split FSD50K's comma-separated label cell into normalized labels."""
    return [label.strip() for label in value.split(",") if label.strip()]


def _normalize_license(value: Any) -> str | None:
    """Normalize FSD50K license labels and Creative Commons URLs.

    Only CC0 and the plain Attribution (CC-BY) license are accepted.
    NonCommercial, ShareAlike, NoDerivatives, Sampling+, and unknown
    license identifiers are deliberately rejected.
    """
    text = str(value or "").strip().lower().replace("_", "-")
    if not text:
        return None

    # FSD50K's official clip metadata stores full Creative Commons URLs,
    # for example http://creativecommons.org/licenses/by/3.0/.
    parsed = urlparse(text)
    if parsed.scheme in {"http", "https"} and parsed.netloc.lower() in {
        "creativecommons.org", "www.creativecommons.org"
    }:
        parts = [part.lower() for part in parsed.path.strip("/").split("/") if part]
        # CC0 uses /publicdomain/zero/1.0/, while CC licenses use /licenses/<code>/<version>/.
        if len(parts) >= 2 and parts[0] == "publicdomain" and parts[1] == "zero":
            return "CC0"
        if len(parts) >= 2 and parts[0] == "licenses":
            license_code = parts[1]
            if license_code == "zero":
                return "CC0"
            if license_code == "by":
                return "CC-BY"
            return None

    compact = text.replace(" ", "").replace("-", "").replace("/", "")
    if any(token in compact for token in (
        "noncommercial", "sampling", "sharealike", "noderivatives",
        "by-nc", "by-sa", "by-nd",
    )):
        return None
    if compact in {"cc0", "creativecommons0", "creativecommonszero", "zero"}:
        return "CC0"
    if compact in {"ccby", "attribution", "creativecommonsattribution"}:
        return "CC-BY"
    return None


def _metadata_value(metadata: dict[str, Any], *keys: str) -> str:
    """Return the first non-empty metadata field among known FSD50K key variants."""
    for key in keys:
        value = metadata.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read an FSD50K ground-truth CSV while preserving its label cell."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def import_fsd50k(
    dataset_root: str | Path,
    output_manifest: str | Path,
    *,
    class_map: dict[str, str] | None = None,
    include_eval: bool = True,
) -> dict[str, Any]:
    """Create a normalized manifest with uploader-disjoint train/validation/test splits.

    Only CC0 and CC-BY clips are imported. Official source split membership is
    retained in ``source_split``. Uploader groups represented in the official
    eval set are assigned wholly to test; remaining dev uploader groups are
    deterministically divided between train and validation. This prevents
    clips from the same uploader crossing evaluation partitions.
    Clips mapping to multiple coarse classes are skipped to avoid inventing a
    single label for multi-label audio.
    """
    root = Path(dataset_root).resolve()
    mapping = class_map or DEFAULT_CLASS_MAP
    invalid_targets = set(mapping.values()) - VALID_LABELS
    if invalid_targets:
        raise ValueError(f"Class map contains unsupported targets: {sorted(invalid_targets)}")

    specs = [
        ("dev", root / "FSD50K.ground_truth" / "dev.csv",
         root / "FSD50K.metadata" / "dev_clips_info_FSD50K.json",
         root / "FSD50K.dev_audio", None),
    ]
    if include_eval:
        specs.append((
            "eval", root / "FSD50K.ground_truth" / "eval.csv",
            root / "FSD50K.metadata" / "eval_clips_info_FSD50K.json",
            root / "FSD50K.eval_audio", "test",
        ))

    records: list[dict[str, Any]] = []
    counts = {
        "rows_seen": 0, "imported": 0, "excluded_license": 0,
        "unmapped": 0, "ambiguous": 0, "missing_audio": 0,
    }
    skipped_missing: list[str] = []

    for subset, csv_path, metadata_path, audio_dir, fixed_split in specs:
        if not csv_path.is_file() or not metadata_path.is_file() or not audio_dir.is_dir():
            raise FileNotFoundError(
                f"Missing FSD50K {subset} files. Expected {csv_path}, {metadata_path}, {audio_dir}."
            )
        metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        rows = _load_rows(csv_path)
        for row in rows:
            counts["rows_seen"] += 1
            file_id = str(row.get("fname", "")).strip()
            if not file_id:
                continue
            clip_metadata = metadata_payload.get(file_id, metadata_payload.get(str(int(file_id)) if file_id.isdigit() else file_id, {}))
            if not isinstance(clip_metadata, dict):
                clip_metadata = {}
            license_name = _normalize_license(_metadata_value(clip_metadata, "license", "license_name"))
            if license_name is None:
                counts["excluded_license"] += 1
                continue

            raw_labels = _split_labels(row.get("labels", ""))
            mapped = sorted({mapping[label] for label in raw_labels if label in mapping})
            if not mapped:
                counts["unmapped"] += 1
                continue
            if len(mapped) != 1:
                counts["ambiguous"] += 1
                continue
            target_label = mapped[0]

            source_split = fixed_split
            if source_split is None:
                raw_split = str(row.get("split", "")).strip().lower()
                source_split = {"train": "train", "val": "validation", "validation": "validation"}.get(raw_split)
            if source_split is None:
                raise ValueError(
                    f"Unexpected or missing FSD50K source split for clip {file_id}: {row.get('split')!r}"
                )

            audio_path = audio_dir / f"{file_id}.wav"
            if not audio_path.is_file():
                counts["missing_audio"] += 1
                skipped_missing.append(file_id)
                continue

            uploader = _metadata_value(clip_metadata, "uploader", "username", "user")
            if not uploader:
                raise ValueError(
                    f"FSD50K uploader metadata missing for clip {file_id}; "
                    "refusing to create a potentially leaky split group."
                )
            title = _metadata_value(clip_metadata, "title")
            attribution = f"{uploader} — {title}" if title else uploader
            digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
            records.append({
                "record_id": f"fsd50k-{subset}-{file_id}",
                "label": target_label,
                "audio_path": str(audio_path),
                "sample_rate": 44100,
                "session_id": f"FSD50K-{subset}",
                "split_group": f"FSD50K-uploader-{uploader}",
                "source_split": source_split,
                "review_status": "confirmed_by_dataset",
                "source_dataset": "FSD50K",
                "source_dataset_id": file_id,
                "source_labels": raw_labels,
                "license": license_name,
                "attribution": attribution,
                "source_audio_sha256": digest,
                "uploader": uploader,
                "title": title,
            })
            counts["imported"] += 1

    # Keep every uploader in exactly one partition. If an uploader appears
    # anywhere in the official eval subset, reserve all of that uploader's
    # clips (including any dev clips) for test. Split remaining dev uploaders
    # deterministically between train and validation.
    groups_with_eval: set[str] = {
        record["split_group"] for record in records if record["source_split"] == "test"
    }
    dev_groups = sorted({
        record["split_group"] for record in records
        if record["split_group"] not in groups_with_eval
    })
    ordered_dev_groups = sorted(
        dev_groups,
        key=lambda group: hashlib.sha256(
            f"caevris-fsd50k-uploader-split-v1:{group}".encode("utf-8")
        ).hexdigest(),
    )
    if not ordered_dev_groups:
        raise ValueError(
            "No uploader groups remain for training after reserving the official eval subset."
        )
    validation_count = (
        max(1, round(len(ordered_dev_groups) * 0.15))
        if len(ordered_dev_groups) >= 2
        else 0
    )
    validation_groups = (
        set(ordered_dev_groups[-validation_count:])
        if validation_count
        else set()
    )
    group_split: dict[str, str] = {
        group: "test" for group in groups_with_eval
    }
    group_split.update({
        group: ("validation" if group in validation_groups else "train")
        for group in ordered_dev_groups
    })
    for record in records:
        record["split"] = group_split[record["split_group"]]

    # Defensive invariant: no uploader may cross train/validation/test.
    group_splits: dict[str, set[str]] = {}
    for record in records:
        group_splits.setdefault(record["split_group"], set()).add(record["split"])
    leaked = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leaked:
        raise RuntimeError(f"Internal uploader split assignment error: {list(leaked)[:5]}")

    destination = Path(output_manifest).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "source_dataset": "FSD50K",
        "source_url": "https://zenodo.org/records/4060432",
        "license_policy": ["CC0", "CC-BY"],
        "excluded_licenses": ["CC-BY-NC", "CC Sampling+", "unknown"],
        "class_map": mapping,
        "split_policy": (
            "Uploader-disjoint: uploader groups appearing in official eval are test; "
            "remaining dev uploader groups are deterministically split into train/validation. "
            "Original FSD50K partition is retained per record as source_split."
        ),
        "record_count": len(records),
        "counts": counts,
        "records": records,
    }
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": str(destination), **counts, "groups": len(group_splits)}

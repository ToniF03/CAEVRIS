"""License-aware importer for the ESC-50 environmental sound dataset."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter
from typing import Any

from ..dataset import VALID_LABELS
from .common import (
    assign_group_splits,
    build_import_report,
    license_is_allowed,
    normalize_license,
    progress_iter,
    sha256_file,
)

ESC50_CLASS_MAP = {
    "dog": "animal_sound",
    "rooster": "animal_sound",
    "pig": "animal_sound",
    "cow": "animal_sound",
    "frog": "animal_sound",
    "cat": "animal_sound",
    "hen": "animal_sound",
    "insects": "animal_sound",
    "sheep": "animal_sound",
    "crow": "animal_sound",
    "crickets": "animal_sound",
    "chirping_birds": "animal_sound",
    "rain": "environmental_sound",
    "sea_waves": "environmental_sound",
    "crackling_fire": "environmental_sound",
    "water_drops": "environmental_sound",
    "wind": "environmental_sound",
    "pouring_water": "environmental_sound",
    "thunderstorm": "environmental_sound",
    "crying_baby": "human_vocalization",
    "sneezing": "human_vocalization",
    "breathing": "human_vocalization",
    "coughing": "human_vocalization",
    "laughing": "human_vocalization",
    "snoring": "human_vocalization",
    "clapping": "impact_sound",
    "footsteps": "impact_sound",
    "door_wood_knock": "impact_sound",
    "mouse_click": "impact_sound",
    "glass_breaking": "impact_sound",
    "can_opening": "impact_sound",
    "brushing_teeth": "mechanical_sound",
    "toilet_flush": "mechanical_sound",
    "door_wood_creaks": "mechanical_sound",
    "washing_machine": "mechanical_sound",
    "vacuum_cleaner": "mechanical_sound",
    "clock_alarm": "mechanical_sound",
    "clock_tick": "mechanical_sound",
    "keyboard_typing": "mechanical_sound",
    "helicopter": "mechanical_sound",
    "chainsaw": "mechanical_sound",
    "siren": "mechanical_sound",
    "car_horn": "mechanical_sound",
    "engine": "mechanical_sound",
    "train": "mechanical_sound",
    "church_bells": "mechanical_sound",
    "airplane": "mechanical_sound",
    "fireworks": "environmental_sound",
    "hand_saw": "mechanical_sound",
}


def _parse_clip_licenses(license_path: Path) -> dict[str, dict[str, str]]:
    """Parse ESC-50's per-clip attribution list, indexed by filename stem."""
    text = license_path.read_text(encoding="utf-8", errors="replace")
    parsed: dict[str, dict[str, str]] = {}
    pattern = re.compile(
        r"^\s*-\s*\[([^\]]+)\]\s*:\s*(.*?)\s+by\s+(.*?)\s+\[([^\]]+)\]\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    for match in pattern.finditer(text):
        filename, description, creator, raw_license = match.groups()
        stem = Path(filename).stem.casefold()
        url_match = re.search(r"https?://\S+", description)
        entry = {
            "license": normalize_license(raw_license) or "",
            "creator": creator.strip(),
            "source_url": url_match.group(0).rstrip(").,") if url_match else "",
            "source_description": description.strip(),
            "raw_license": raw_license.strip(),
        }
        parsed[stem] = entry
        source_id = re.search(r"-(\d+)(?:-[A-Z])?$", stem, re.IGNORECASE)
        if source_id:
            parsed.setdefault(source_id.group(1), entry)
    return parsed


def import_esc50(
    dataset_root: str | Path,
    output_manifest: str | Path,
    *,
    seed: int = 42,
    include_noncommercial: bool = True,
) -> dict[str, Any]:
    """Import ESC-50 clips with individual licenses and source-file-disjoint splits.

    The ESC-50 collection is distributed under CC BY-NC 3.0. The ESC-10
    subset has a separate CC BY 3.0 statement, but this importer includes the
    complete ESC-50 set for this explicitly noncommercial project. Individual
    clip licenses are still checked; Sampling+, ShareAlike, NoDerivatives,
    and unknown clip licenses are excluded.
    """
    root = Path(dataset_root).resolve()
    csv_path = root / "meta" / "esc50.csv"
    audio_dir = root / "audio"
    license_path = root / "LICENSE"
    for required in (csv_path, license_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required ESC-50 file not found: {required}")
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"ESC-50 audio directory not found: {audio_dir}")
    if not include_noncommercial:
        raise ValueError("Full ESC-50 import requires explicit noncommercial mode.")

    clip_licenses = _parse_clip_licenses(license_path)
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    counts: Counter[str] = Counter()
    staged: list[dict[str, Any]] = []
    for row in progress_iter(rows, total=len(rows), description="ESC-50 import", unit="clip"):
        counts["rows_seen"] += 1
        filename = row["filename"]
        category = row["category"].strip()
        label = ESC50_CLASS_MAP.get(category)
        if label not in VALID_LABELS:
            counts["unmapped_category"] += 1
            continue

        audio_path = audio_dir / filename
        if not audio_path.is_file():
            counts["missing_audio"] += 1
            continue

        clip = (
            clip_licenses.get(Path(filename).stem.casefold())
            or clip_licenses.get(str(row.get("src_file", "")).casefold())
        )
        if clip is None or not clip.get("license"):
            counts["unknown_clip_license"] += 1
            continue
        if not license_is_allowed(clip["license"]):
            counts["excluded_license"] += 1
            continue

        digest = sha256_file(audio_path)
        source_id = str(row.get("src_file") or Path(filename).stem)
        group_id = f"ESC50-source-{source_id}"
        staged.append({
            "record_id": f"esc50-{Path(filename).stem}",
            "label": label,
            "audio_path": str(audio_path),
            "sample_rate": 44100,
            "session_id": f"ESC50-fold-{row.get('fold', 'unknown')}",
            "split_group": group_id,
            "source_dataset": "ESC-50",
            "source_dataset_id": Path(filename).stem,
            "source_labels": [category],
            "license": clip["license"],
            "dataset_license": "CC-BY-NC-3.0",
            "attribution": clip["creator"],
            "source_url": clip["source_url"],
            "source_description": clip["source_description"],
            "raw_clip_license": clip["raw_license"],
            "source_audio_sha256": digest,
            "source_fold": int(row["fold"]),
            "esc10": row.get("esc10", "").strip().lower() == "true",
            "review_status": "confirmed_by_dataset",
        })
        counts["accepted_before_split"] += 1

    split_map = assign_group_splits([record["split_group"] for record in staged], seed)
    for record in staged:
        record["split"] = split_map[record["split_group"]]
        record["source_split"] = f"fold-{record['source_fold']}"
        counts["imported"] += 1

    report = build_import_report(staged, counts)
    payload = {
        "schema_version": 1,
        "source_dataset": "ESC-50",
        "source_url": "https://github.com/karolpiczak/ESC-50",
        "dataset_license": "CC-BY-NC-3.0",
        "noncommercial_use_only": True,
        "class_map": ESC50_CLASS_MAP,
        "split_policy": (
            "Deterministic source-file-disjoint split grouped by ESC-50 src_file; "
            "official fold is retained as source_split metadata."
        ),
        "license_policy": {
            "accepted": ["CC0", "CC-BY", "CC-BY-NC"],
            "excluded": ["CC-BY-SA", "CC-BY-ND", "CC-Sampling+", "unknown"],
        },
        "counts": report,
        "records": staged,
    }
    destination = Path(output_manifest).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": str(destination), **report}


__all__ = ["ESC50_CLASS_MAP", "import_esc50"]

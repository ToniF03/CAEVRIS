"""License-aware importer for MUSAN speech, music, and noise recordings."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import wave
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

AUDIO_SUFFIXES = {".wav"}
MUSAN_LABELS = {
    "speech": "human_speech",
    "music": "music_sound",
    "noise": "background_noise",
}
DEFAULT_LICENSE_KEY = "__musan_subsource_default__"
# Backwards-compatible alias used by the existing MUSAN importer tests.
DEFAULT_KEY = DEFAULT_LICENSE_KEY
GLOBAL_PUBLIC_DOMAIN_SUBSOURCES = {
    "free-sound": ("PUBLIC-DOMAIN", "FreeSound selected recordings marked Public Domain"),
}
ID_PATTERN = re.compile(r"\b(?:speech|music|noise)-[a-z0-9][a-z0-9-]*\b", re.IGNORECASE)
SEPARATOR_PATTERN = re.compile(r"^\s*={3,}\s*$")
LICENSE_PATTERN = re.compile(
    r"(?:license\s*:\s*)?(CC\s*BY(?:\s*-\s*(?:NC|SA|ND))?\s*[\d.]*|"
    r"Attribution(?:\s*-\s*NonCommercial|\s*-\s*Share\s*Alike)?\s*[\d.]*|"
    r"Public\s+Domain|CC0|CC-Sampling\+)",
    re.IGNORECASE,
)


def _license_from_block(block: str) -> tuple[str | None, str | None]:
    """Extract a normalized license and attribution details from a metadata block."""
    match = LICENSE_PATTERN.search(block)
    if not match:
        return None, None
    raw = match.group(1).strip()
    normalized = normalize_license(raw)
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    attribution_lines = [
        line for line in lines
        if not ID_PATTERN.search(line)
        and not SEPARATOR_PATTERN.match(line)
        and line.casefold() != raw.casefold()
    ]
    return normalized, " | ".join(attribution_lines[:8]) or None


def parse_musan_license_file(
    license_path: str | Path,
    *,
    subsource: str,
) -> dict[str, dict[str, str]]:
    """Parse per-clip licenses and an explicit leading subsource-wide declaration.

    A global default is emitted only when the LICENSE file explicitly contains
    a license declaration in a block without clip identifiers. The caller must
    opt into that exact default; directory names alone never imply a license.
    """
    path = Path(license_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if SEPARATOR_PATTERN.match(line):
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))

    parsed: dict[str, dict[str, str]] = {}
    default_license: str | None = None
    default_attribution: str | None = None

    for block_index, block in enumerate(blocks):
        identifiers = {match.group(0).casefold() for match in ID_PATTERN.finditer(block)}
        license_name, attribution = _license_from_block(block)

        if not identifiers:
            # Only a leading, explicit declaration may become a subsource default.
            if block_index == 0 and license_name:
                default_license = license_name
                default_attribution = attribution
            continue

        effective_license = license_name or default_license
        effective_attribution = attribution or default_attribution
        if effective_license:
            for identifier in identifiers:
                parsed[identifier] = {
                    "license": effective_license,
                    "attribution": effective_attribution or "",
                    "license_source": str(path),
                    "source_group": f"{subsource}-collection",
                }

    if default_license:
        parsed[DEFAULT_LICENSE_KEY] = {
            "license": default_license,
            "attribution": default_attribution or "",
            "license_source": str(path),
            "source_group": f"{subsource}-collection",
        }

    return parsed


def parse_librivox_annotations(
    annotation_path: str | Path,
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Parse MUSAN LibriVox speaker and language annotations.

    Each valid line contains an audio ID, a speaker gender marker and
    a language identifier. Invalid lines and duplicate IDs are counted.
    The first valid occurrence of a duplicate ID is retained.
    """
    path = Path(annotation_path)
    annotations: dict[str, dict[str, str]] = {}
    counts: Counter[str] = Counter()

    if not path.is_file():
        counts["annotation_file_missing"] += 1
        return annotations, dict(counts)

    for raw_line in path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 3:
            counts["annotation_invalid_lines"] += 1
            continue

        identifier, gender, language = parts
        identifier = identifier.casefold()
        gender = gender.casefold()
        language = language.casefold()

        if not re.fullmatch(r"speech-librivox-\d{4}", identifier):
            counts["annotation_invalid_lines"] += 1
            continue

        if gender not in {"f", "m"}:
            counts["annotation_invalid_lines"] += 1
            continue

        if not re.fullmatch(r"[a-z][a-z-]*", language):
            counts["annotation_invalid_lines"] += 1
            continue

        if identifier in annotations:
            counts["annotation_duplicate_ids"] += 1
            continue

        annotations[identifier] = {
            "language": language,
            "speaker_gender": gender,
        }
        counts["annotations_loaded"] += 1

    return annotations, dict(counts)


def _read_wav_metadata(path: Path) -> tuple[int, int, int]:
    """Validate a source WAV as uncompressed mono PCM16."""
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getcomptype() != "NONE"
            or audio.getsampwidth() != 2
            or audio.getnchannels() != 1
        ):
            raise ValueError(
                "MUSAN importer currently accepts uncompressed mono PCM16 WAV only."
            )
        return audio.getframerate(), audio.getnframes(), audio.getnchannels()


def import_musan(
    dataset_root: str | Path,
    output_manifest: str | Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Import MUSAN audio while preserving license, attribution, and split provenance."""
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MUSAN root not found: {root}")

    counts: Counter[str] = Counter()
    staged: list[dict[str, Any]] = []

    for partition, label in MUSAN_LABELS.items():
        partition_dir = root / partition
        if not partition_dir.is_dir():
            counts["missing_partition"] += 1
            continue

        for subsource_dir in sorted(
            path for path in partition_dir.iterdir() if path.is_dir()
        ):
            license_path = subsource_dir / "LICENSE"
            if not license_path.is_file():
                counts["missing_license_file"] += 1
                continue

            license_map = parse_musan_license_file(
                license_path,
                subsource=subsource_dir.name,
            )

            is_librivox = (
                partition == "speech"
                and subsource_dir.name.casefold() == "librivox"
            )
            librivox_annotations: dict[str, dict[str, str]] = {}

            if is_librivox:
                annotation_path = subsource_dir / "ANNOTATIONS"
                librivox_annotations, annotation_counts = (
                    parse_librivox_annotations(annotation_path)
                )
                counts.update(annotation_counts)

            default_info = license_map.get(DEFAULT_LICENSE_KEY)

            if subsource_dir.name.casefold() == "free-sound":
                license_text = license_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).casefold()
                if "all selected recordings were marked in the public domain" in license_text:
                    default_info = {
                        "license": "PUBLIC-DOMAIN",
                        "attribution": "FreeSound selected recordings marked Public Domain",
                        "license_source": str(license_path),
                        "source_group": "free-sound-collection",
                    }

            audio_files = sorted(
                path for path in subsource_dir.rglob("*")
                if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES
            )

            if is_librivox:
                audio_ids = {path.stem.casefold() for path in audio_files}
                annotation_ids = set(librivox_annotations)
                counts["annotation_missing_for_audio"] += len(
                    audio_ids - annotation_ids
                )
                counts["annotation_without_audio"] += len(
                    annotation_ids - audio_ids
                )

            for audio_path in progress_iter(
                audio_files,
                total=len(audio_files),
                description=f"MUSAN {partition}/{subsource_dir.name}",
                unit="clip",
            ):
                counts["files_seen"] += 1
                identifier = audio_path.stem.casefold()
                license_info = license_map.get(identifier) or default_info
                if license_info is None:
                    counts["unknown_license_or_unmatched_id"] += 1
                    continue

                license_name = license_info["license"]
                if not license_is_allowed(license_name):
                    counts["excluded_license"] += 1
                    continue

                try:
                    sample_rate, frame_count, channels = _read_wav_metadata(audio_path)
                except (wave.Error, OSError, ValueError):
                    counts["unsupported_or_invalid_audio"] += 1
                    continue

                digest = sha256_file(audio_path)

                # Lizenzgruppen können ganze Subsources umfassen.
                # Sie sind deshalb nicht automatisch geeignete Splitgruppen.
                license_group = license_info.get("source_group") or identifier

                # Jede MUSAN-Aufnahme erhält zunächst eine eigene Splitgruppe.
                # So können unabhängige Aufnahmen derselben Subsource
                # auf unterschiedliche Splits verteilt werden.
                group_id = f"MUSAN-{partition}-{subsource_dir.name}-{identifier}"

                annotation = (
                    librivox_annotations.get(identifier)
                    if is_librivox
                    else None
                )
                annotation_status = (
                    "annotated"
                    if annotation is not None
                    else "missing"
                    if is_librivox
                    else "not_applicable"
                )

                staged.append({
                    "record_id": f"musan-{partition}-{subsource_dir.name}-{identifier}",
                    "label": label,
                    "license_source_group": license_group,
                    "audio_path": str(audio_path),
                    "sample_rate": sample_rate,
                    "session_id": f"MUSAN-{partition}-{subsource_dir.name}",
                    "split_group": group_id,
                    "source_dataset": "MUSAN",
                    "source_dataset_id": identifier,
                    "source_partition": partition,
                    "source_subsource": subsource_dir.name,
                    "language": (
                        annotation["language"]
                        if annotation is not None
                        else None
                    ),
                    "speaker_gender": (
                        annotation["speaker_gender"]
                        if annotation is not None
                        else None
                    ),
                    "annotation_status": annotation_status,
                    "annotation_source": (
                        "MUSAN_ANNOTATIONS"
                        if annotation is not None
                        else None
                    ),
                    "source_labels": [partition],
                    "license": license_name,
                    "attribution": license_info.get("attribution", ""),
                    "license_source": license_info.get(
                        "license_source",
                        str(license_path),
                    ),
                    "source_audio_sha256": digest,
                    "frame_count": frame_count,
                    "channels": channels,
                    "review_status": "confirmed_by_dataset",
                    "label_note": (
                        "MUSAN noise-pool label; not a fine-grained event annotation."
                        if partition == "noise"
                        else "MUSAN source partition label."
                    ),
                })
                counts["accepted_before_split"] += 1

    split_map = assign_group_splits(
        [record["split_group"] for record in staged],
        seed,
    )
    for record in staged:
        record["split"] = split_map[record["split_group"]]
        counts["imported"] += 1

    report = build_import_report(staged, counts)

    # Preserve LibriVox annotation statistics in the import report.
    for key, value in counts.items():
        if key.startswith("annotation_") or key == "annotations_loaded":
            report[key] = int(value)
    payload = {
        "schema_version": 1,
        "source_dataset": "MUSAN",
        "source_url": "https://www.openslr.org/17/",
        "license_policy": {
            "accepted": [
                "CC0",
                "PUBLIC-DOMAIN",
                "PUBLIC-DOMAIN-US",
                "CC-BY",
                "CC-BY-NC",
            ],
            "excluded": [
                "CC-BY-SA",
                "CC-BY-ND",
                "CC-Sampling+",
                "unknown",
            ],
        },
        "class_map": MUSAN_LABELS,
        "split_policy": (
            "Deterministic source-group-disjoint split within MUSAN subsources; "
            "source partition and subsource remain in every record."
        ),
        "counts": report,
        "records": staged,
    }

    destination = Path(output_manifest).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"manifest": str(destination), **report}


__all__ = [
    "DEFAULT_LICENSE_KEY",
    "DEFAULT_KEY",
    "MUSAN_LABELS",
    "import_musan",
    "parse_librivox_annotations",
    "parse_musan_license_file",
]

"""Manifest loading and leakage-safe dataset record handling."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

# Eight broad acoustic classes. ``unknown`` is reserved for inference/review and
# is intentionally not a supervised training class.
VALID_LABELS = {
    "human_speech",
    "human_vocalization",
    "mechanical_sound",
    "impact_sound",
    "environmental_sound",
    "animal_sound",
    "music_sound",
    "background_noise",
}
REVIEWED_STATUSES = {"confirmed_by_user", "confirmed_by_dataset"}


@dataclass(frozen=True, slots=True)
class AudioRecord:
    """Describe one reviewed clip and its recording/source provenance."""

    record_id: str
    label: str
    audio_path: Path
    sample_rate: int
    session_id: str
    split_group: str
    start_sample: int | None = None
    end_sample: int | None = None
    source_sha256: str | None = None
    split: str | None = None
    source_dataset: str | None = None
    license: str | None = None
    attribution: str | None = None


def _resolve_dataset_root(manifest_path: Path, payload: dict[str, Any]) -> Path:
    """Resolve relative clip paths for the supported manifest layouts."""
    if "records" in payload:
        return manifest_path.parent.parent
    return manifest_path.parent


def load_reviewed_records(
    manifest_path: str | Path,
    *,
    allowed_labels: set[str] | None = None,
) -> list[AudioRecord]:
    """Load confirmed user- or dataset-labelled clips, excluding unknown labels.

    External dataset imports may carry official train/validation/test splits.
    Those splits are preserved by the feature builder rather than randomized.
    """
    path = Path(manifest_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    root = _resolve_dataset_root(path, payload)
    permitted = allowed_labels if allowed_labels is not None else VALID_LABELS
    raw_records = payload.get("records", payload.get("events", []))
    session_default = (
        payload.get("session_id")
        or payload.get("source_session_id")
        or payload.get("source_sha256", path.stem)
    )
    source_hash = payload.get("source_sha256")
    records: list[AudioRecord] = []

    for item in raw_records:
        label = item.get("label")
        status = item.get("review_status")
        if status not in REVIEWED_STATUSES or label not in permitted:
            continue
        relative_audio = item.get("audio_path") or item.get("clip_path")
        if not relative_audio:
            continue
        candidate = Path(relative_audio)
        audio_path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio clip for {item.get('event_id', item.get('record_id', 'unknown'))} "
                f"not found: {audio_path}"
            )
        session_id = str(item.get("session_id") or item.get("source_session_id") or session_default)
        records.append(AudioRecord(
            record_id=str(item.get("event_id") or item.get("record_id")),
            label=str(label),
            audio_path=audio_path,
            sample_rate=int(item.get("sample_rate") or payload.get("sample_rate", 16000)),
            session_id=session_id,
            split_group=str(item.get("split_group") or session_id),
            start_sample=item.get("start_sample"),
            end_sample=item.get("end_sample"),
            source_sha256=item.get("source_audio_sha256") or source_hash,
            split=item.get("split"),
            source_dataset=item.get("source_dataset") or payload.get("source_dataset"),
            license=item.get("license"),
            attribution=item.get("attribution"),
        ))
    return records


def validate_class_coverage(records: list[AudioRecord]) -> dict[str, int]:
    """Count examples per supervised class without inventing missing classes."""
    counts = {label: 0 for label in sorted(VALID_LABELS)}
    for record in records:
        counts[record.label] = counts.get(record.label, 0) + 1
    return counts

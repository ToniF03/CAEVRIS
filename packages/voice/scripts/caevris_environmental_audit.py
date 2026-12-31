"""Run automated metadata, split, duplicate, and optional WAV integrity audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


VALID_SPLITS = {"train", "validation", "test"}
REQUIRED_FIELDS = ("record_id", "label", "audio_path", "split")


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON object from disk."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file's SHA-256 digest without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _issue(severity: str, code: str, message: str, record_id: str | None = None) -> dict[str, str]:
    """Create one consistently structured audit issue."""
    item = {"severity": severity, "code": code, "message": message}
    if record_id is not None:
        item["record_id"] = record_id
    return item


def inspect_wav(path: Path) -> dict[str, Any]:
    """Read basic WAV metadata and verify that the container can be parsed."""
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        return {
            "channels": wav_file.getnchannels(),
            "sample_rate": rate,
            "sample_width_bytes": wav_file.getsampwidth(),
            "frames": frames,
            "duration_seconds": frames / rate if rate else 0.0,
            "compression_type": wav_file.getcomptype(),
        }


def analyze_dataset(
    manifest: dict[str, Any],
    decisions: dict[str, Any] | None = None,
    check_audio: bool = False,
    verify_hashes: bool = False,
) -> dict[str, Any]:
    """Analyze manifest consistency, distributions, duplicates, leakage, and review decisions."""
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError("Manifest must contain a 'records' list.")

    issues: list[dict[str, str]] = []
    labels: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    label_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    source_by_label: dict[str, Counter[str]] = defaultdict(Counter)
    record_ids: dict[str, int] = {}
    hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    audio_stats: list[dict[str, Any]] = []
    missing_audio_count = 0
    verified_hash_count = 0

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            issues.append(_issue("error", "INVALID_RECORD", f"Record at index {index} is not an object."))
            continue

        record_id = str(record.get("record_id") or f"<index:{index}>")
        for field in REQUIRED_FIELDS:
            if record.get(field) in (None, ""):
                issues.append(_issue("error", "MISSING_FIELD", f"Missing required field '{field}'.", record_id))

        label = str(record.get("label") or "<missing>")
        split = str(record.get("split") or "<missing>")
        source = str(record.get("source_dataset") or "<missing>")
        labels[label] += 1
        splits[split] += 1
        sources[source] += 1
        label_by_split[split][label] += 1
        source_by_label[label][source] += 1

        if record_id in record_ids:
            issues.append(_issue(
                "error", "DUPLICATE_RECORD_ID",
                f"Record ID also appears at index {record_ids[record_id]}.", record_id
            ))
        else:
            record_ids[record_id] = index

        if split not in VALID_SPLITS:
            issues.append(_issue("error", "INVALID_SPLIT", f"Unexpected split '{split}'.", record_id))

        group = record.get("split_group")
        if group:
            groups[(source, str(group))].add(split)

        declared_hash = record.get("source_audio_sha256")
        if declared_hash:
            hashes[str(declared_hash).lower()].append({
                "record_id": record_id,
                "label": label,
                "split": split,
                "source_dataset": source,
            })

        audio_value = record.get("audio_path")
        if check_audio and audio_value:
            audio_path = Path(str(audio_value))
            if not audio_path.is_file():
                missing_audio_count += 1
                issues.append(_issue("error", "AUDIO_MISSING", f"Audio file not found: {audio_path}", record_id))
            else:
                try:
                    wav_info = inspect_wav(audio_path)
                    audio_stats.append({"record_id": record_id, **wav_info})
                    if wav_info["frames"] <= 0:
                        issues.append(_issue("error", "AUDIO_EMPTY", "WAV contains no frames.", record_id))
                    if wav_info["sample_rate"] <= 0:
                        issues.append(_issue("error", "INVALID_SAMPLE_RATE", "WAV sample rate is invalid.", record_id))
                except (wave.Error, OSError, EOFError) as exc:
                    issues.append(_issue("error", "WAV_UNREADABLE", f"Cannot parse WAV: {exc}", record_id))

                if verify_hashes and declared_hash:
                    try:
                        actual_hash = sha256_file(audio_path)
                        verified_hash_count += 1
                        if actual_hash.lower() != str(declared_hash).lower():
                            issues.append(_issue(
                                "error", "HASH_MISMATCH",
                                "Actual file SHA-256 differs from source_audio_sha256.", record_id
                            ))
                    except OSError as exc:
                        issues.append(_issue("error", "HASH_READ_ERROR", str(exc), record_id))

    leaking_groups = []
    for (source, group), group_splits in groups.items():
        if len(group_splits) > 1:
            leaking_groups.append({
                "source_dataset": source,
                "split_group": group,
                "splits": sorted(group_splits),
            })
            issues.append(_issue(
                "error", "SPLIT_GROUP_LEAKAGE",
                f"Split group occurs in multiple splits: {sorted(group_splits)}."
            ))

    duplicate_hashes = []
    cross_split_hashes = []
    for digest, entries in hashes.items():
        if len(entries) > 1:
            duplicate_hashes.append({"sha256": digest, "records": entries})
            split_set = {entry["split"] for entry in entries}
            if len(split_set) > 1:
                cross_split_hashes.append({"sha256": digest, "records": entries})
                issues.append(_issue(
                    "error", "DUPLICATE_AUDIO_CROSSES_SPLITS",
                    f"Identical declared audio hash occurs in splits {sorted(split_set)}."
                ))
            else:
                issues.append(_issue(
                    "warning", "DUPLICATE_AUDIO",
                    f"Declared audio hash occurs {len(entries)} times in split {next(iter(split_set))}."
                ))

    review_summary: dict[str, Any] = {
        "decision_counts": {},
        "reviewed_records_found_in_manifest": 0,
        "reviewed_records_missing_from_manifest": [],
        "mapped_label_counts": {},
        "decision_manifest_conflicts": [],
    }
    if decisions is not None:
        decision_counts: Counter[str] = Counter()
        mapped_counts: Counter[str] = Counter()
        manifest_ids = set(record_ids)
        for record_id, decision in decisions.items():
            if not isinstance(decision, dict):
                issues.append(_issue("warning", "INVALID_REVIEW_DECISION", "Decision entry is not an object.", str(record_id)))
                continue
            decision_name = str(decision.get("decision") or "<missing>")
            decision_counts[decision_name] += 1
            mapped = decision.get("mapped_labels") or []
            for mapped_label in mapped:
                mapped_counts[str(mapped_label)] += 1
            if record_id in manifest_ids:
                review_summary["reviewed_records_found_in_manifest"] += 1
            else:
                review_summary["reviewed_records_missing_from_manifest"].append(str(record_id))

            if decision_name == "EXCLUDE" and record_id in manifest_ids:
                review_summary["decision_manifest_conflicts"].append({
                    "record_id": str(record_id),
                    "kind": "EXCLUDED_RECORD_STILL_IN_MANIFEST",
                })
            if decision_name != "EXCLUDE" and record_id in manifest_ids:
                record = records[record_ids[record_id]]
                manifest_label = str(record.get("label") or "")
                if mapped and manifest_label not in {str(value) for value in mapped}:
                    review_summary["decision_manifest_conflicts"].append({
                        "record_id": str(record_id),
                        "kind": "MAPPED_LABEL_DIFFERS_FROM_MANIFEST",
                        "manifest_label": manifest_label,
                        "mapped_labels": [str(value) for value in mapped],
                    })

        review_summary["decision_counts"] = dict(sorted(decision_counts.items()))
        review_summary["mapped_label_counts"] = dict(sorted(mapped_counts.items()))

    severity_counts = Counter(issue["severity"] for issue in issues)
    return {
        "schema_version": 1,
        "dataset_name": manifest.get("dataset_name", "<not specified>"),
        "manifest_record_count": len(records),
        "manifest_declared_record_count": manifest.get("record_count"),
        "record_count_matches_manifest": manifest.get("record_count") in (None, len(records)),
        "class_counts": dict(sorted(labels.items())),
        "split_counts": dict(sorted(splits.items())),
        "source_counts": dict(sorted(sources.items())),
        "class_by_split": {key: dict(sorted(value.items())) for key, value in sorted(label_by_split.items())},
        "source_by_class": {key: dict(sorted(value.items())) for key, value in sorted(source_by_label.items())},
        "split_group_count": len(groups),
        "split_group_leakage_count": len(leaking_groups),
        "split_group_leakage": leaking_groups,
        "duplicate_hash_group_count": len(duplicate_hashes),
        "duplicate_hash_groups": duplicate_hashes,
        "cross_split_duplicate_hash_count": len(cross_split_hashes),
        "cross_split_duplicate_hashes": cross_split_hashes,
        "audio_check": {
            "enabled": check_audio,
            "files_missing": missing_audio_count,
            "files_parsed": len(audio_stats),
            "hashes_verified": verified_hash_count,
            "wav_metadata": audio_stats,
        },
        "review_decisions": review_summary,
        "issue_counts": dict(sorted(severity_counts.items())),
        "issues": issues,
    }


def write_outputs(report: dict[str, Any], output_json: Path, output_csv: Path) -> None:
    """Write the full JSON report and a flat CSV issue list."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["severity", "code", "record_id", "message"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["issues"])


def main() -> int:
    """Parse CLI arguments, run the audit, and save machine-readable reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to dataset_manifest.json")
    parser.add_argument("--decisions", type=Path, help="Optional taxonomy review decisions JSON")
    parser.add_argument("--check-audio", action="store_true", help="Check WAV readability and basic metadata.")
    parser.add_argument("--verify-hashes", action="store_true", help="Recompute SHA-256 for audio files; implies --check-audio.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/environmental/dataset-audit-v01"),
        help="Directory for JSON and CSV reports.",
    )
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    decisions = load_json(args.decisions) if args.decisions else None
    check_audio = args.check_audio or args.verify_hashes
    report = analyze_dataset(manifest, decisions, check_audio, args.verify_hashes)
    json_path = args.output_dir / "audit_report.json"
    csv_path = args.output_dir / "audit_issues.csv"
    write_outputs(report, json_path, csv_path)

    print(f"Records: {report['manifest_record_count']}")
    print(f"Classes: {len(report['class_counts'])}")
    print(f"Splits: {report['split_counts']}")
    print(f"Split-group leakage: {report['split_group_leakage_count']}")
    print(f"Duplicate hash groups: {report['duplicate_hash_group_count']}")
    print(f"Issues: {report['issue_counts']}")
    print(f"JSON report: {json_path.resolve()}")
    print(f"CSV issues: {csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

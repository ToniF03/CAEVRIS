"""Audit external audio manifests against their source license metadata."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from caevris_voice.environmental.fsd50k import _normalize_license
from caevris_voice.environmental.sources.common import normalize_license
from caevris_voice.environmental.sources.esc50 import _parse_clip_licenses
from caevris_voice.environmental.sources.musan import (
    DEFAULT_LICENSE_KEY,
    parse_musan_license_file,
)


def _load_manifest(path: Path) -> dict[str, Any]:
    """Load a JSON manifest and require a records list."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("records"), list):
        raise ValueError(f"Manifest has no records list: {path}")
    return payload


def _esc50_license_lookup(
    license_map: dict[str, dict[str, str]],
    source_id: str,
) -> dict[str, str] | None:
    """Resolve an ESC-50 clip license by exact stem, then source recording ID."""
    normalized_id = source_id.casefold()
    exact = license_map.get(normalized_id)
    if exact:
        return exact

    # ESC-50 audio names append a category index to the source recording stem.
    # The LICENSE file usually lists the source recording stem without that index.
    match = re.search(r"-(\d+)-[a-z]-(\d+)$", normalized_id, re.IGNORECASE)
    if match:
        return license_map.get(match.group(1))
    return None


def audit_musan_manifest(manifest_path: Path, dataset_root: Path) -> dict[str, Any]:
    """Verify MUSAN licenses using per-clip entries or explicit source-wide declarations."""
    payload = _load_manifest(manifest_path)
    checked: Counter[str] = Counter()
    verified: Counter[str] = Counter()
    failures: list[dict[str, str]] = []
    cache: dict[str, dict[str, dict[str, str]]] = {}

    for record in payload["records"]:
        subsource = str(record.get("source_subsource", ""))
        partition = str(record.get("source_partition", ""))
        source_id = str(record.get("source_dataset_id", "")).casefold()
        license_path = dataset_root / partition / subsource / "LICENSE"
        if not license_path.is_file():
            failures.append({
                "record_id": str(record.get("record_id")),
                "subsource": subsource,
                "reason": "license_file_missing",
            })
            continue

        key = str(license_path.resolve())
        if key not in cache:
            cache[key] = parse_musan_license_file(license_path, subsource=subsource)
        license_map = cache[key]
        info = license_map.get(source_id) or license_map.get(DEFAULT_LICENSE_KEY)

        if subsource.casefold() == "free-sound":
            # MUSAN's bundled FreeSound LICENSE uses the wording
            # "marked as in the Public Domain". Normalize whitespace so
            # line wrapping does not affect the declaration check. Keep the
            # full, source-specific statement mandatory; a generic mention
            # of "public domain" is not sufficient evidence.
            license_text = " ".join(
                license_path.read_text(encoding="utf-8", errors="replace").casefold().split()
            )
            has_explicit_public_domain_declaration = bool(
                re.search(
                    r"\ball selected recordings were marked as in the public domain\b",
                    license_text,
                )
            )
            expected = (
                "PUBLIC-DOMAIN"
                if has_explicit_public_domain_declaration
                else None
            )
        else:
            expected = info.get("license") if info else None

        checked[subsource] += 1
        actual = record.get("license")
        if expected is not None and actual == expected:
            verified[subsource] += 1
        else:
            failures.append({
                "record_id": str(record.get("record_id")),
                "subsource": subsource,
                "expected": str(expected),
                "actual": str(actual),
                "reason": "license_mismatch_or_unresolved",
            })

    subsource_report = {
        name: {
            "records_checked": checked[name],
            "verified": verified[name],
            "failed": checked[name] - verified[name],
        }
        for name in sorted(checked)
    }
    return {
        "source_dataset": "MUSAN",
        "records_checked": sum(checked.values()),
        "subsource_counts": dict(sorted(checked.items())),
        "subsource_audit": subsource_report,
        "verified": sum(verified.values()),
        "failure_count": len(failures),
        "failures": failures[:100],
        "status": "ok" if not failures else "failed",
    }


def audit_esc50_manifest(manifest_path: Path, dataset_root: Path) -> dict[str, Any]:
    """Verify ESC-50 clip licenses using exact stems or LICENSE source IDs."""
    payload = _load_manifest(manifest_path)
    license_path = dataset_root / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError(license_path)
    license_map = _parse_clip_licenses(license_path)
    failures: list[dict[str, str]] = []
    verified = 0

    for record in payload["records"]:
        source_id = str(record.get("source_dataset_id", ""))
        info = _esc50_license_lookup(license_map, source_id)
        expected = info.get("license") if info else None
        actual = record.get("license")
        if expected is not None and expected == actual:
            verified += 1
        else:
            failures.append({
                "record_id": str(record.get("record_id")),
                "expected": str(expected),
                "actual": str(actual),
                "reason": "license_mismatch_or_unresolved",
            })

    return {
        "source_dataset": "ESC-50",
        "records_checked": len(payload["records"]),
        "verified": verified,
        "failure_count": len(failures),
        "dataset_license": payload.get("dataset_license"),
        "noncommercial_use_only": payload.get("noncommercial_use_only", True),
        "failures": failures[:100],
        "status": "ok" if not failures else "failed",
    }


def audit_fsd50k_manifest(manifest_path: Path, dataset_root: Path) -> dict[str, Any]:
    """Verify FSD50K clip licenses against the original flat metadata JSON files."""
    payload = _load_manifest(manifest_path)
    metadata_files = {
        "dev": dataset_root / "FSD50K.metadata" / "dev_clips_info_FSD50K.json",
        "eval": dataset_root / "FSD50K.metadata" / "eval_clips_info_FSD50K.json",
    }
    metadata: dict[str, dict[str, Any]] = {}
    for subset, path in metadata_files.items():
        if path.is_file():
            metadata[subset] = json.loads(path.read_text(encoding="utf-8"))
    failures: list[dict[str, str]] = []
    for record in payload["records"]:
        subset = "eval" if str(record.get("record_id", "")).startswith("fsd50k-eval-") else "dev"
        file_id = str(record.get("source_dataset_id", ""))
        raw = metadata.get(subset, {}).get(file_id, {})
        raw_license = raw.get("license") if isinstance(raw, dict) else None
        expected = _normalize_license(raw_license)
        if expected != record.get("license"):
            failures.append({
                "record_id": str(record.get("record_id")),
                "expected": str(expected),
                "actual": str(record.get("license")),
                "reason": "license_mismatch_or_unresolved",
            })
    return {
        "source_dataset": "FSD50K",
        "records_checked": len(payload["records"]),
        "verified": len(payload["records"]) - len(failures),
        "failure_count": len(failures),
        "failures": failures[:100],
        "status": "ok" if not failures else "failed",
    }


def main() -> int:
    """Run source-specific license audits and write a machine-readable report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsd50k-manifest", type=Path, required=True)
    parser.add_argument("--fsd50k-root", type=Path, required=True)
    parser.add_argument("--esc50-manifest", type=Path, required=True)
    parser.add_argument("--esc50-root", type=Path, required=True)
    parser.add_argument("--musan-manifest", type=Path, required=True)
    parser.add_argument("--musan-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("datasets/environmental/external/license_audit.json"))
    args = parser.parse_args()

    report = {
        "schema_version": 1,
        "policy": "Every imported record must match its source license declaration.",
        "sources": {
            "FSD50K": audit_fsd50k_manifest(args.fsd50k_manifest, args.fsd50k_root),
            "ESC-50": audit_esc50_manifest(args.esc50_manifest, args.esc50_root),
            "MUSAN": audit_musan_manifest(args.musan_manifest, args.musan_root),
        },
    }
    report["status"] = (
        "ok" if all(item["status"] == "ok" for item in report["sources"].values())
        else "failed"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nAudit report: {args.output.resolve()}")
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())

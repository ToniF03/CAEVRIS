"""Focused tests for the environmental source-license audit fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure the voice package root (which contains the scripts directory) is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from caevris_voice.environmental.sources.musan import (
    DEFAULT_LICENSE_KEY,
    parse_musan_license_file,
)
from scripts.audit_environmental_licenses import (
    _esc50_license_lookup,
    audit_musan_manifest,
)


def test_esc50_audit_resolves_license_by_source_recording_id() -> None:
    """Resolve a clip stem with category suffix to the LICENSE source ID."""
    license_map = {
        "100032": {"license": "CC0"},
        "1-100032-a": {"license": "CC0"},
    }
    result = _esc50_license_lookup(license_map, "1-100032-A-0")
    assert result is not None
    assert result["license"] == "CC0"


def test_musan_audit_parser_exposes_explicit_global_license(tmp_path: Path) -> None:
    """Expose an explicit LibriVox-wide Public Domain statement for auditing."""
    license_path = tmp_path / "LICENSE"
    license_path.write_text(
        "All LibriVox recordings are in the Public Domain.\n",
        encoding="utf-8",
    )
    parsed = parse_musan_license_file(license_path, subsource="librivox")
    assert parsed[DEFAULT_LICENSE_KEY]["license"] == "PUBLIC-DOMAIN"


def test_musan_audit_parser_does_not_infer_default_from_subsource_name(tmp_path: Path) -> None:
    """Do not infer a blanket license from a subsource name without a declaration."""
    license_path = tmp_path / "LICENSE"
    license_path.write_text(
        "speech-librivox-0001\nspeech-librivox-0002\n",
        encoding="utf-8",
    )
    parsed = parse_musan_license_file(license_path, subsource="librivox")
    assert DEFAULT_LICENSE_KEY not in parsed


def _write_musan_fixture(tmp_path: Path, license_text: str, actual_license: str = "PUBLIC-DOMAIN") -> tuple[Path, Path]:
    """Create a minimal MUSAN FreeSound source tree and matching manifest."""
    dataset_root = tmp_path / "musan"
    license_path = dataset_root / "noise" / "free-sound" / "LICENSE"
    license_path.parent.mkdir(parents=True)
    license_path.write_text(license_text, encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "records": [{
                "record_id": "musan-noise-free-sound-noise-free-sound-0000",
                "source_partition": "noise",
                "source_subsource": "free-sound",
                "source_dataset_id": "noise-free-sound-0000",
                "license": actual_license,
            }]
        }),
        encoding="utf-8",
    )
    return manifest_path, dataset_root


def test_freesound_audit_accepts_exact_musan_public_domain_declaration(tmp_path: Path) -> None:
    """Accept PUBLIC-DOMAIN only when the bundled FreeSound declaration matches."""
    manifest_path, dataset_root = _write_musan_fixture(
        tmp_path,
        "All selected recordings were marked as in the Public Domain\non Free Sound.",
    )
    report = audit_musan_manifest(manifest_path, dataset_root)
    assert report["status"] == "ok"
    assert report["verified"] == 1
    assert report["failure_count"] == 0


def test_freesound_audit_rejects_generic_public_domain_mention(tmp_path: Path) -> None:
    """Reject a generic Public Domain mention without the explicit MUSAN statement."""
    manifest_path, dataset_root = _write_musan_fixture(
        tmp_path,
        "Some recordings may be in the Public Domain.",
    )
    report = audit_musan_manifest(manifest_path, dataset_root)
    assert report["status"] == "failed"
    assert report["verified"] == 0
    assert report["failure_count"] == 1


def test_freesound_audit_rejects_manifest_license_mismatch(tmp_path: Path) -> None:
    """Reject a manifest license that conflicts with the explicit source declaration."""
    manifest_path, dataset_root = _write_musan_fixture(
        tmp_path,
        "All selected recordings were marked as in the Public Domain.",
        actual_license="CC-BY",
    )
    report = audit_musan_manifest(manifest_path, dataset_root)
    assert report["status"] == "failed"
    assert report["verified"] == 0
    assert report["failure_count"] == 1

"""Shared licensing, hashing, and split utilities for external audio imports."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
import sys
import time
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

ALLOWED_LICENSE_PREFIXES = (
    "CC0",
    "PUBLIC-DOMAIN",
    "CC-BY-",
    "CC-BY-NC-",
)
EXCLUDED_LICENSE_MARKERS = ("SA", "ND", "SAMPLING")


def sha256_file(path: Path) -> str:
    """Calculate a file SHA-256 digest without loading the complete file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_license(raw: str | None) -> str | None:
    """Normalize supported license descriptions while preserving restrictive variants."""
    if not raw:
        return None
    text = raw.strip().upper().replace("_", "-")
    compact = re.sub(r"[\s/]+", "-", text)
    compact = re.sub(r"-+", "-", compact)

    if "SAMPLING+" in compact or "SAMPLING-PLUS" in compact:
        return "CC-SAMPLING+"
    if "PUBLIC DOMAIN" in text or compact in {"PUBLIC-DOMAIN", "PD"}:
        return "PUBLIC-DOMAIN"
    if "CC0" in compact or "CC-ZERO" in compact:
        return "CC0"

    version_match = re.search(r"(?:3\.0|2\.5|4\.0|1\.0)", compact)
    version = version_match.group(0) if version_match else "UNSPECIFIED"
    has_nc = "NONCOMMERCIAL" in compact or "BY-NC" in compact or "ATTRIBUTION-NONCOMMERCIAL" in compact
    has_sa = "SHAREALIKE" in compact or "SHARE-ALIKE" in compact or "BY-SA" in compact
    has_nd = "NODERIVATIVES" in compact or "NO-DERIVATIVES" in compact or "BY-ND" in compact

    if has_sa:
        return f"CC-BY-SA-{version}"
    if has_nd:
        return f"CC-BY-ND-{version}"
    if has_nc:
        return f"CC-BY-NC-{version}"
    if "CC-BY" in compact or "ATTRIBUTION" in compact:
        return f"CC-BY-{version}"
    return None


def license_is_allowed(license_name: str | None) -> bool:
    """Apply CAEVRIS's current noncommercial import allowlist."""
    if not license_name:
        return False
    if any(marker in license_name for marker in EXCLUDED_LICENSE_MARKERS):
        return False
    return license_name == "CC0" or license_name.startswith(ALLOWED_LICENSE_PREFIXES)


def assign_group_splits(group_ids: list[str], seed: int = 42) -> dict[str, str]:
    """Assign complete source groups deterministically to train, validation, and test."""
    unique_groups = sorted(set(group_ids))
    if len(unique_groups) < 3:
        return {group: "unassigned" for group in unique_groups}

    ordered = sorted(
        unique_groups,
        key=lambda group: hashlib.sha256(
            f"caevris-external-split-v1:{seed}:{group}".encode("utf-8")
        ).hexdigest(),
    )
    count = len(ordered)
    split_map: dict[str, str] = {}
    for index, group in enumerate(ordered):
        fraction = (index + 0.5) / count
        split_map[group] = (
            "train" if fraction < 0.70
            else "validation" if fraction < 0.85
            else "test"
        )
    for required, group in zip(("train", "validation", "test"), ordered[:3]):
        split_map[group] = required
    return split_map


def build_import_report(records: list[dict[str, Any]], counts: Counter[str]) -> dict[str, Any]:
    """Summarize accepted records by class, license, and split."""
    class_counts = Counter(record["label"] for record in records)
    license_counts = Counter(record["license"] for record in records)
    split_counts = Counter(record["split"] for record in records)
    return {
        "counts": dict(counts),
        "imported": len(records),
        "class_counts": dict(sorted(class_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "split_group_count": len({record["split_group"] for record in records}),
    }


_T = TypeVar("_T")


def progress_iter(
    iterable: Iterable[_T],
    *,
    total: int,
    description: str,
    unit: str = "file",
) -> Iterator[_T]:
    """Yield items with tqdm progress or a lightweight standard-library fallback."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        started = time.monotonic()
        for index, item in enumerate(iterable, start=1):
            yield item
            if index == 1 or index == total or index % max(1, total // 20) == 0:
                elapsed = max(time.monotonic() - started, 1e-9)
                print(
                    f"{description}: {index}/{total} {unit} "
                    f"({index / elapsed:.1f} {unit}/s)",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        yield from tqdm(iterable, total=total, desc=description, unit=unit)

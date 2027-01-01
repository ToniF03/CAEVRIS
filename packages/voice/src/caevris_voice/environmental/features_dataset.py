"""Build and audit fixed-shape Log-Mel features for environmental audio."""
from __future__ import annotations

import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from caevris_voice.audio.features.extractor import FeatureConfig, FeatureExtractor
from caevris_voice.audio.resampling import resample_audio

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 32_000
FEATURE_SHAPE = (198, 64)
VALID_SPLITS = {"train", "validation", "test"}


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 digest without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    """Decode uncompressed PCM WAV audio to mono float32 and return its sample rate."""
    with wave.open(str(path), "rb") as stream:
        if stream.getcomptype() != "NONE":
            raise ValueError(f"{path}: compressed WAV is unsupported.")
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        rate = stream.getframerate()
        raw = stream.readframes(stream.getnframes())
    if channels < 1 or rate < 1 or not raw:
        raise ValueError(f"{path}: invalid or empty WAV.")
    if width == 1:
        audio = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 3:
        octets = np.frombuffer(raw, np.uint8)
        if octets.size % 3:
            raise ValueError(f"{path}: incomplete 24-bit PCM sample.")
        triplets = octets.reshape(-1, 3).astype(np.int32)
        values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        audio = values.astype(np.float32) / 8388608.0
    elif width == 4:
        audio = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported PCM sample width {width}.")
    if audio.size % channels:
        raise ValueError(f"{path}: incomplete channel frame.")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError(f"{path}: decoded signal is empty or non-finite.")
    return np.asarray(audio, dtype=np.float32), rate


def center_window(audio: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return one deterministic two-second center crop or symmetric zero padding."""
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Audio must be a non-empty mono signal.")
    if signal.size >= WINDOW_SAMPLES:
        start = (signal.size - WINDOW_SAMPLES) // 2
        return signal[start:start + WINDOW_SAMPLES].copy(), start, WINDOW_SAMPLES
    missing = WINDOW_SAMPLES - signal.size
    left = missing // 2
    padded = np.pad(signal, (left, missing - left))
    return padded.astype(np.float32), -left, int(signal.size)


def make_extractor() -> FeatureExtractor:
    """Create the frozen environmental Log-Mel feature configuration."""
    return FeatureExtractor(FeatureConfig(
        sample_rate=SAMPLE_RATE, frame_length_ms=25.0, hop_length_ms=10.0,
        n_fft=512, n_mels=64, f_min=0.0, f_max=8000.0, pad_end=False,
    ))


def build_features(
    source_manifest: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract one deterministic 2-second Log-Mel tensor for every source record."""
    source_path = Path(source_manifest).resolve()
    output_root = Path(output_dir).resolve()
    feature_root = output_root / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    records = source.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Source manifest must contain a non-empty records list.")

    extractor = make_extractor()
    output_records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    classes: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    used_feature_paths: dict[str, str] = {}

    try:
        from tqdm import tqdm
        iterator = tqdm(records, desc="Environmental features", unit="clip")
    except ImportError:
        iterator = records

    for index, record in enumerate(iterator):
        record_id = str(record.get("record_id", f"record-{index}"))
        try:
            label = str(record["label"])
            split = str(record["split"])
            if split not in VALID_SPLITS:
                raise ValueError(f"Invalid split {split!r}.")
            audio_path = Path(str(record["audio_path"])).resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            audio_hash = sha256_file(audio_path)
            declared_hash = record.get("source_audio_sha256")
            if declared_hash and declared_hash != audio_hash:
                raise ValueError("Source audio SHA-256 mismatch.")
            audio, source_rate = load_pcm_wav(audio_path)
            source_samples = int(audio.size)
            if source_rate != SAMPLE_RATE:
                audio = resample_audio(audio, source_rate, SAMPLE_RATE)
            window, crop_start, valid_samples = center_window(audio)
            features = np.asarray(extractor.extract(window).log_mel, dtype=np.float32)
            if features.shape != FEATURE_SHAPE or not np.all(np.isfinite(features)):
                raise ValueError(f"Invalid Log-Mel output: shape={features.shape}.")
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in record_id)
            relative_path = Path("features") / f"{safe_id}.npy"
            relative_key = relative_path.as_posix().casefold()
            previous_id = used_feature_paths.get(relative_key)
            if previous_id is not None and previous_id != record_id:
                raise ValueError(
                    f"Feature path collision: {previous_id!r} and {record_id!r} "
                    f"both map to {relative_key!r}."
                )
            used_feature_paths[relative_key] = record_id
            target = output_root / relative_path
            if target.exists() and not overwrite:
                raise FileExistsError(f"{target} exists; use --overwrite or a fresh output directory.")
            temporary = target.with_name(target.name + ".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, features, allow_pickle=False)
            temporary.replace(target)
            output_records.append({
                "record_id": record_id,
                "feature_path": relative_path.as_posix(),
                "feature_sha256": sha256_file(target),
                "feature_shape": list(features.shape),
                "dtype": "float32",
                "label": label,
                "split": split,
                "split_group": record.get("split_group"),
                "source_dataset": record.get("source_dataset"),
                "source_dataset_id": record.get("source_dataset_id"),
                "source_audio_sha256": audio_hash,
                "source_audio_path": str(audio_path),
                "source_sample_rate": int(source_rate),
                "source_duration_seconds": source_samples / source_rate,
                "crop_start_seconds": crop_start / SAMPLE_RATE,
                "crop_valid_duration_seconds": valid_samples / SAMPLE_RATE,
                "license": record.get("license"),
                "attribution": record.get("attribution"),
            })
            classes[label] += 1
            splits[split] += 1
        except Exception as exc:
            failures.append({"record_id": record_id, "error": f"{type(exc).__name__}: {exc}"})

    feature_manifest = {
        "schema_version": 2,
        "dataset_name": "CAEVRIS Environmental Features V0.2",
        "source_manifest": str(source_path),
        # Paths in records are relative to output_root; keep their resolution base explicit.
        "feature_path_base": str(output_root),
        "feature_root": str(feature_root.resolve()),
        "taxonomy": source.get("taxonomy", sorted(classes)),
        "feature_config": {
            "sample_rate": SAMPLE_RATE, "window_seconds": 2.0,
            "frame_length_ms": 25.0, "hop_length_ms": 10.0,
            "n_fft": 512, "n_mels": 64, "f_min": 0.0, "f_max": 8000.0,
            "pad_end": False, "window_policy": "deterministic_center_crop_or_center_pad",
            "expected_shape": list(FEATURE_SHAPE),
        },
        "record_count": len(output_records), "failed_count": len(failures),
        "class_counts": dict(sorted(classes.items())),
        "split_counts": dict(sorted(splits.items())),
        "failures": failures, "records": output_records,
    }
    manifest_path = output_root / "feature_manifest.json"
    manifest_path.write_text(json.dumps(feature_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "output_dir": str(output_root), "feature_manifest": str(manifest_path),
        "records_seen": len(records), "features_written": len(output_records),
        "failed": len(failures), "classes": dict(sorted(classes.items())),
        "splits": dict(sorted(splits.items())),
    }


def audit_features(feature_manifest_path: str | Path) -> dict[str, Any]:
    """Audit feature integrity, manifest summaries, class coverage, and split isolation."""
    manifest_path = Path(feature_manifest_path).resolve()
    root = manifest_path.parent
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    configured_feature_root = payload.get("feature_root")
    feature_root = (
        Path(str(configured_feature_root)).expanduser().resolve()
        if configured_feature_root
        else root
    )
    configured_path_base = payload.get("feature_path_base")
    # Legacy manifests store paths relative to their original manifest directory.
    # V0.5 manifests set feature_path_base explicitly because they are relocated.
    feature_path_base = (
        Path(str(configured_path_base)).expanduser().resolve()
        if configured_path_base
        else root
    )
    if not feature_root.is_dir():
        raise ValueError(f"Configured feature_root is not a directory: {feature_root}")
    if not feature_path_base.is_dir():
        raise ValueError(f"Configured feature_path_base is not a directory: {feature_path_base}")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Feature manifest has no records list.")

    errors: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_paths: dict[str, str] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)
    audio_hash_splits: dict[str, set[str]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    split_class_counts: dict[str, Counter[str]] = {split: Counter() for split in VALID_SPLITS}
    valid_record_count = 0

    try:
        from tqdm import tqdm
        iterator = tqdm(enumerate(records), total=len(records), desc="Auditing features", unit="feature")
    except ImportError:
        iterator = enumerate(records)

    for index, record in iterator:
        record_id = str(record.get("record_id", f"index-{index}"))
        try:
            if not record_id.strip():
                raise ValueError("Empty record_id.")
            if record_id in seen_ids:
                raise ValueError("Duplicate record_id.")
            seen_ids.add(record_id)

            label = str(record.get("label") or "").strip()
            split = str(record.get("split") or "").strip()
            group = str(record.get("split_group") or "").strip()
            if not label:
                raise ValueError("Missing label.")
            if split not in VALID_SPLITS:
                raise ValueError(f"Invalid split {split!r}.")
            if not group:
                raise ValueError("Missing split_group; refusing to assume record-level isolation.")

            feature_value = str(record.get("feature_path") or "").strip()
            if not feature_value:
                raise ValueError("Missing feature_path.")
            candidate = Path(feature_value).expanduser()
            path = (
                candidate.resolve()
                if candidate.is_absolute()
                else (feature_path_base / candidate).resolve()
            )
            try:
                path.relative_to(feature_root)
            except ValueError as exc:
                raise ValueError(
                    f"Feature path escapes configured feature_root ({feature_root})."
                ) from exc
            path_key = path.as_posix().casefold()
            previous_id = seen_paths.get(path_key)
            if previous_id is not None:
                raise ValueError(f"Duplicate feature_path also used by record {previous_id!r}.")
            seen_paths[path_key] = record_id

            if not path.is_file():
                raise FileNotFoundError(path)
            if sha256_file(path) != record.get("feature_sha256"):
                raise ValueError("Feature SHA-256 mismatch.")
            array = np.load(path, allow_pickle=False)
            if array.shape != FEATURE_SHAPE or array.dtype != np.float32:
                raise ValueError(f"Unexpected feature array {array.shape}/{array.dtype}.")
            if not np.all(np.isfinite(array)):
                raise ValueError("Feature array contains non-finite values.")

            group_splits[group].add(split)
            source_audio_hash = str(record.get("source_audio_sha256") or "").strip().lower()
            if source_audio_hash:
                audio_hash_splits[source_audio_hash].add(split)
            class_counts[label] += 1
            split_counts[split] += 1
            split_class_counts[split][label] += 1
            valid_record_count += 1
        except Exception as exc:
            errors.append({"record_id": record_id, "error": f"{type(exc).__name__}: {exc}"})

    leakage = {group: sorted(values) for group, values in group_splits.items() if len(values) > 1}
    if leakage:
        errors.append({"record_id": "__split_leakage__", "error": f"{len(leakage)} groups cross splits."})
    audio_leakage = {digest: sorted(values) for digest, values in audio_hash_splits.items() if len(values) > 1}
    if audio_leakage:
        errors.append({"record_id": "__audio_hash_leakage__", "error": f"{len(audio_leakage)} source audio hashes occur across splits."})

    expected = set(payload.get("taxonomy") or class_counts)
    missing = {split: sorted(expected - set(counts)) for split, counts in split_class_counts.items()}
    for split, absent in missing.items():
        if absent:
            errors.append({
                "record_id": f"__missing_classes_{split}__",
                "error": f"Classes missing from {split}: {', '.join(absent)}",
            })

    if int(payload.get("failed_count", 0)) != 0:
        errors.append({
            "record_id": "__feature_build_failures__",
            "error": f'{payload["failed_count"]} source records failed feature extraction.',
        })

    # Aggregate fields are checked against the actual record list, not trusted as source of truth.
    expected_summaries = {
        "record_count": len(records),
        "class_counts": dict(sorted(class_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
    }
    for field, actual in expected_summaries.items():
        stored = payload.get(field)
        if stored != actual:
            errors.append({
                "record_id": f"__manifest_{field}__",
                "error": f"Stored {field} does not match records (stored={stored!r}, actual={actual!r}).",
            })

    report = {
        "schema_version": 2,
        "feature_manifest": str(manifest_path),
        "feature_root": str(feature_root),
        "feature_path_base": str(feature_path_base),
        "records_checked": len(records),
        "valid_records": valid_record_count,
        "error_count": len(errors),
        "class_counts": dict(sorted(class_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "split_class_counts": {split: dict(sorted(counts.items())) for split, counts in split_class_counts.items()},
        "missing_classes_by_split": missing,
        "split_group_count": len(group_splits),
        "leaking_group_count": len(leakage),
        "leaking_audio_hash_count": len(audio_leakage),
        "unique_feature_paths": len(seen_paths),
        "errors": errors[:500],
        "status": "ok" if not errors else "failed",
    }
    (root / "feature_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report

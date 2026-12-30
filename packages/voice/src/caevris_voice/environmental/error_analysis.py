"""Batch error analysis for CAEVRIS environmental sound classifiers."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model_v03 import EnvironmentalCNN

EXPECTED_SHAPE = (198, 64)


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest using bounded-memory reads."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_metadata(source_manifest: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load original dataset metadata indexed by stable record_id."""
    if source_manifest is None:
        return {}
    path = Path(source_manifest).resolve()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Source manifest must contain a records list.")
    metadata: dict[str, dict[str, Any]] = {}
    try:
        from tqdm import tqdm
        iterator = tqdm(records, desc="Indexing source metadata", unit="record")
    except ImportError:
        iterator = records
    for record in iterator:
        record_id = str(record.get("record_id", ""))
        if not record_id:
            raise ValueError("Source manifest contains a record without record_id.")
        if record_id in metadata:
            raise ValueError(f"Duplicate record_id in source manifest: {record_id}")
        metadata[record_id] = record
    return metadata


class ErrorAnalysisDataset(Dataset):
    """Load feature arrays and retain their manifest metadata for error reports."""

    def __init__(self, manifest_path: str | Path, class_labels: list[str]) -> None:
        """Load the manifest and select only records assigned to the test split."""
        self.manifest_path = Path(manifest_path).resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError("Feature manifest must contain a records list.")
        self.root = self.manifest_path.parent
        self.class_labels = list(class_labels)
        self.class_to_index = {label: index for index, label in enumerate(self.class_labels)}
        self.records = [record for record in records if record.get("split") == "test"]
        if not self.records:
            raise ValueError("No test records found in feature manifest.")
        unknown = sorted({str(r.get("label")) for r in self.records} - set(self.class_to_index))
        if unknown:
            raise ValueError(f"Test manifest contains unknown labels: {unknown}")

    def __len__(self) -> int:
        """Return the number of test records."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load one finite float32 Log-Mel array and its integer target."""
        record = self.records[index]
        path = (self.root / str(record["feature_path"])).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature for {record.get('record_id')}: {path}")
        array = np.load(path, allow_pickle=False)
        if array.shape != EXPECTED_SHAPE or array.dtype != np.float32:
            raise ValueError(
                f"{record.get('record_id')}: expected float32 {EXPECTED_SHAPE}, "
                f"got {array.dtype} {array.shape}."
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{record.get('record_id')}: feature contains non-finite values.")
        target = self.class_to_index[str(record["label"])]
        return torch.from_numpy(np.ascontiguousarray(array[None, ...])), target


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a CSV report with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze_environmental_errors(
    feature_manifest: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    source_manifest: str | Path | None = None,
    batch_size: int = 32,
    device_name: str = "auto",
    num_workers: int = 0,
) -> dict[str, Any]:
    """Run test-set inference and export per-sample, error, and aggregate reports."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative.")
    manifest_path = Path(feature_manifest).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    class_labels = checkpoint.get("class_labels")
    if not isinstance(class_labels, list) or len(class_labels) != 8:
        raise ValueError("Checkpoint does not contain the expected eight class_labels.")
    model = EnvironmentalCNN(num_classes=len(class_labels))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    dataset = ErrorAnalysisDataset(manifest_path, class_labels)
    source_metadata = load_source_metadata(source_manifest)
    if source_metadata:
        feature_ids = {str(record.get("record_id")) for record in dataset.records}
        missing_metadata = sorted(feature_ids - set(source_metadata))
        if missing_metadata:
            raise ValueError(
                f"Source manifest is missing metadata for {len(missing_metadata)} test records; "
                f"first IDs: {missing_metadata[:5]}"
            )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    try:
        from tqdm import tqdm
        iterator = tqdm(loader, desc="CAEVRIS error analysis", unit="batch")
    except ImportError:
        iterator = loader

    predictions: list[dict[str, Any]] = []
    confusion = np.zeros((len(class_labels), len(class_labels)), dtype=np.int64)
    top1_conf_correct: list[float] = []
    top1_conf_wrong: list[float] = []
    cursor = 0

    with torch.inference_mode():
        for features, targets in iterator:
            logits = model(features.to(device, non_blocking=device.type == "cuda"))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            target_values = targets.numpy()
            top_indices = np.argsort(probabilities, axis=1)[:, ::-1][:, :3]
            for row_index, target_index in enumerate(target_values):
                record = dataset.records[cursor]
                cursor += 1
                probs = probabilities[row_index]
                predicted_index = int(top_indices[row_index, 0])
                correct = predicted_index == int(target_index)
                confusion[int(target_index), predicted_index] += 1
                (top1_conf_correct if correct else top1_conf_wrong).append(float(probs[predicted_index]))
                top3 = [
                    {
                        "label": class_labels[int(class_index)],
                        "probability": float(probs[int(class_index)]),
                    }
                    for class_index in top_indices[row_index]
                ]
                original = source_metadata.get(str(record.get("record_id")), {})
                enriched = {**record, **original}
                predictions.append({
                    "record_id": record.get("record_id"),
                    "true_label": class_labels[int(target_index)],
                    "predicted_label": class_labels[predicted_index],
                    "correct": bool(correct),
                    "top1_probability": float(probs[predicted_index]),
                    "top2_label": top3[1]["label"],
                    "top2_probability": top3[1]["probability"],
                    "top3_label": top3[2]["label"],
                    "top3_probability": top3[2]["probability"],
                    "top3": top3,
                    "source_dataset": enriched.get("source_dataset"),
                    "source_dataset_id": enriched.get("source_dataset_id"),
                    "source_subsource": enriched.get("source_subsource"),
                    "source_labels": enriched.get("source_labels"),
                    "split_group": record.get("split_group"),
                    "feature_path": record.get("feature_path"),
                    "source_audio_sha256": record.get("source_audio_sha256"),
                    "license": record.get("license"),
                    "attribution": record.get("attribution"),
                })

    errors = [row for row in predictions if not row["correct"]]
    class_metrics: dict[str, Any] = {}
    for index, label in enumerate(class_labels):
        support = int(confusion[index].sum())
        tp = int(confusion[index, index])
        predicted_count = int(confusion[:, index].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics[label] = {
            "support": support,
            "correct": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "errors": support - tp,
        }

    pair_counts = Counter((row["true_label"], row["predicted_label"]) for row in errors)
    confusion_pairs = [
        {"true_label": true_label, "predicted_label": predicted_label, "count": count}
        for (true_label, predicted_label), count in pair_counts.most_common()
    ]
    source_counts: dict[str, dict[str, int]] = {}
    for row in predictions:
        source = str(row.get("source_dataset") or "UNKNOWN")
        bucket = source_counts.setdefault(source, {"samples": 0, "correct": 0, "errors": 0})
        bucket["samples"] += 1
        bucket["correct"] += int(row["correct"])
        bucket["errors"] += int(not row["correct"])
    for bucket in source_counts.values():
        bucket["accuracy"] = bucket["correct"] / bucket["samples"] if bucket["samples"] else 0.0

    category_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    category_errors: Counter[tuple[str, str, str, str, str]] = Counter()
    for row in predictions:
        raw_labels = row.get("source_labels") or []
        if isinstance(raw_labels, str):
            raw_labels = [raw_labels]
        if not raw_labels:
            raw_labels = ["UNSPECIFIED"]
        for raw_label in raw_labels:
            key = (
                str(row.get("source_dataset") or "UNKNOWN"),
                str(row.get("source_subsource") or "UNKNOWN"),
                str(raw_label),
                str(row["true_label"]),
                str(row["predicted_label"]),
            )
            category_counts[key] += 1
            if not row["correct"]:
                category_errors[key] += 1

    source_label_rows = []
    for key, count in category_counts.most_common():
        source_name, subsource, raw_label, true_label, predicted_label = key
        source_label_rows.append({
            "source_dataset": source_name,
            "source_subsource": subsource,
            "source_label": raw_label,
            "mapped_label": true_label,
            "predicted_label": predicted_label,
            "samples": count,
            "errors": category_errors[key],
            "error_rate": category_errors[key] / count if count else 0.0,
        })

    total = len(predictions)
    correct_total = total - len(errors)
    report = {
        "schema_version": 1,
        "analysis": "CAEVRIS Environmental Error Analyzer V0.1",
        "model_version": checkpoint.get("model_version", "unknown"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_validation_macro_f1": checkpoint.get("validation_macro_f1"),
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "feature_manifest": str(manifest_path),
        "feature_manifest_sha256": sha256_file(manifest_path),
        "source_manifest": str(Path(source_manifest).resolve()) if source_manifest else None,
        "source_manifest_sha256": sha256_file(Path(source_manifest).resolve()) if source_manifest else None,
        "source_metadata_joined": bool(source_metadata),
        "source_label_mapping_rows": len(source_label_rows),
        "device": str(device),
        "sample_count": total,
        "correct_count": correct_total,
        "error_count": len(errors),
        "accuracy": correct_total / total if total else 0.0,
        "macro_f1": float(np.mean([m["f1"] for m in class_metrics.values()])),
        "class_metrics": class_metrics,
        "top_confusion_pairs": confusion_pairs[:30],
        "source_metrics": source_counts,
        "mean_top1_confidence_correct": (
            float(np.mean(top1_conf_correct)) if top1_conf_correct else None
        ),
        "mean_top1_confidence_errors": (
            float(np.mean(top1_conf_wrong)) if top1_conf_wrong else None
        ),
        "confusion_matrix": {
            "labels": class_labels,
            "counts": confusion.tolist(),
        },
        "files": {
            "predictions_csv": "predictions.csv",
            "errors_csv": "errors_only.csv",
            "confusion_matrix_csv": "confusion_matrix.csv",
            "report_json": "error_analysis_report.json",
            "source_label_analysis_csv": "source_label_analysis.csv",
        },
    }

    csv_rows = []
    for row in predictions:
        export_row = dict(row)
        export_row["top3"] = json.dumps(row["top3"], ensure_ascii=False)
        export_row["source_labels"] = json.dumps(row["source_labels"], ensure_ascii=False)
        csv_rows.append(export_row)
    fields = [
        "record_id", "true_label", "predicted_label", "correct", "top1_probability",
        "top2_label", "top2_probability", "top3_label", "top3_probability", "top3",
        "source_dataset", "source_dataset_id", "source_subsource", "source_labels",
        "split_group", "feature_path", "source_audio_sha256", "license", "attribution",
    ]
    _write_csv(output / "predictions.csv", fields, csv_rows)
    _write_csv(output / "errors_only.csv", fields, [
        row for row in csv_rows if not row["correct"]
    ])
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_label/predicted_label", *class_labels])
        for label, row in zip(class_labels, confusion.tolist()):
            writer.writerow([label, *row])
    _write_csv(
        output / "source_label_analysis.csv",
        ["source_dataset", "source_subsource", "source_label", "mapped_label",
         "predicted_label", "samples", "errors", "error_rate"],
        source_label_rows,
    )
    report_path = output / "error_analysis_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(report_path)

    return {
        "status": "ok",
        "device": str(device),
        "samples": total,
        "errors": len(errors),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "report": str(report_path),
        "predictions": str(output / "predictions.csv"),
        "errors_only": str(output / "errors_only.csv"),
    }

"""Reproducible V0.3 training and one-time final test evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .model_v03 import EnvironmentalCNN
from .features_dataset import audit_features

EXPECTED_SHAPE = (198, 64)
VALID_SPLITS = {"train", "validation", "test"}


class LogMelDataset(Dataset):
    """Lazily load fixed-shape Log-Mel arrays from a feature manifest."""

    def __init__(self, manifest_path: str | Path, split: str, classes: list[str]) -> None:
        """Resolve the manifest, select one split, and build integer labels."""
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split: {split}")
        self.manifest_path = Path(manifest_path).resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError("Feature manifest has no records list.")
        self.classes = list(classes)
        self.class_to_index = {label: index for index, label in enumerate(self.classes)}
        self.records = [record for record in records if record.get("split") == split]
        if not self.records:
            raise ValueError(f"No records found for split {split!r}.")
        unknown = sorted({str(r.get("label")) for r in self.records} - set(self.classes))
        if unknown:
            raise ValueError(f"Unknown labels in {split}: {unknown}")
        manifest_root = self.manifest_path.parent
        configured_base = payload.get("feature_path_base")
        self.feature_path_base = (
            Path(str(configured_base)).expanduser().resolve()
            if configured_base else manifest_root
        )
        configured_feature_root = payload.get("feature_root")
        self.feature_root = (
            Path(str(configured_feature_root)).expanduser().resolve()
            if configured_feature_root else self.feature_path_base
        )
        if not self.feature_path_base.is_dir():
            raise ValueError(f"Configured feature_path_base is not a directory: {self.feature_path_base}")
        if not self.feature_root.is_dir():
            raise ValueError(f"Configured feature_root is not a directory: {self.feature_root}")

    def __len__(self) -> int:
        """Return the number of records in this split."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load and validate one feature array and return its class index."""
        record = self.records[index]
        candidate = Path(str(record["feature_path"])).expanduser()
        feature_path = candidate.resolve() if candidate.is_absolute() else (
            self.feature_path_base / candidate
        ).resolve()
        try:
            feature_path.relative_to(self.feature_root)
        except ValueError as exc:
            raise ValueError(
                f"{record['record_id']}: feature path escapes configured feature_root "
                f"({self.feature_root})."
            ) from exc
        if not feature_path.is_file():
            raise FileNotFoundError(f"Missing feature for {record['record_id']}: {feature_path}")
        array = np.load(feature_path, allow_pickle=False)
        if array.shape != EXPECTED_SHAPE or array.dtype != np.float32:
            raise ValueError(
                f"{record['record_id']}: expected float32 {EXPECTED_SHAPE}, "
                f"got {array.dtype} {array.shape}."
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{record['record_id']}: feature contains non-finite values.")
        tensor = torch.from_numpy(np.ascontiguousarray(array[None, ...]))
        return tensor, self.class_to_index[str(record["label"])]


def set_reproducibility(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_class_weights(dataset: LogMelDataset, num_classes: int) -> torch.Tensor:
    """Calculate normalized inverse-frequency weights from training labels only."""
    counts = Counter(dataset.class_to_index[str(record["label"])] for record in dataset.records)
    missing = [index for index in range(num_classes) if counts[index] == 0]
    if missing:
        raise ValueError(f"Training split is missing class indices: {missing}")
    total = sum(counts.values())
    weights = [total / (num_classes * counts[index]) for index in range(num_classes)]
    # Keep extreme minority weights from dominating the first baseline run.
    weights = np.asarray(weights, dtype=np.float32)
    weights /= weights.mean()
    weights = np.clip(weights, 0.25, 4.0)
    # Do not renormalize after clipping: that could push values outside the
    # intended [0.25, 4.0] interval again. CrossEntropyLoss(reduction="mean")
    # already normalizes by the sum of target-class weights in each batch.
    return torch.tensor(weights, dtype=torch.float32)


def calculate_metrics(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> dict[str, Any]:
    """Calculate accuracy, macro-F1, balanced accuracy, per-class scores, and confusion matrix."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(targets.tolist(), predictions.tolist()):
        matrix[int(target), int(prediction)] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1_values: list[float] = []
    for index in range(num_classes):
        true_positive = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted = int(matrix[:, index].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
        per_class[str(index)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "per_class_by_index": per_class,
        "confusion_matrix": matrix.tolist(),
        "sample_count": total,
    }


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    description: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run one training or inference epoch and return loss, targets, and predictions."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    try:
        from tqdm import tqdm
        iterator = tqdm(loader, desc=description, unit="batch", leave=False)
    except ImportError:
        iterator = loader
    with context:
        for inputs, targets in iterator:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = int(targets.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            all_targets.append(targets.detach().cpu().numpy())
            all_predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
    if not total_samples:
        raise ValueError(f"{description} produced no samples.")
    return (
        total_loss / total_samples,
        np.concatenate(all_targets),
        np.concatenate(all_predictions),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically so an interrupted run does not leave a partial report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def run_training_preflight(feature_manifest: str | Path) -> dict[str, Any]:
    """Audit all feature files and validate class/split coverage before training."""
    manifest_path = Path(feature_manifest).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {manifest_path}")

    audit = audit_features(manifest_path)
    if audit.get("status") != "ok" or int(audit.get("error_count", -1)) != 0:
        errors = audit.get("errors", [])
        preview = "; ".join(
            f"{item.get('record_id')}: {item.get('error')}" for item in errors[:8]
        )
        raise ValueError(
            "Environmental feature preflight failed; training was not started. "
            f"status={audit.get('status')!r}, errors={audit.get('error_count')!r}. "
            f"First errors: {preview or 'No error details available.'}"
        )

    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Feature manifest must contain a non-empty records list.")

    classes = sorted({str(record.get("label", "")).strip() for record in records})
    if len(classes) != 8 or "" in classes:
        raise ValueError(f"V0.3 expects exactly 8 non-empty classes, found {len(classes)}: {classes}")

    split_counts = Counter(str(record.get("split", "")).strip() for record in records)
    invalid_splits = sorted(set(split_counts) - VALID_SPLITS)
    if invalid_splits:
        raise ValueError(f"Invalid split names in feature manifest: {invalid_splits}")
    missing_splits = sorted(split for split in VALID_SPLITS if split_counts[split] == 0)
    if missing_splits:
        raise ValueError(f"Feature manifest is missing required splits: {missing_splits}")

    split_labels = {
        split: {
            str(record.get("label", "")).strip()
            for record in records
            if str(record.get("split", "")).strip() == split
        }
        for split in VALID_SPLITS
    }
    missing_classes = {
        split: sorted(set(classes) - split_labels[split])
        for split in VALID_SPLITS if set(classes) - split_labels[split]
    }
    if missing_classes:
        raise ValueError(f"Classes missing from one or more splits: {missing_classes}")

    return {
        "status": "ok",
        "records_checked": audit.get("records_checked"),
        "valid_records": audit.get("valid_records"),
        "split_counts": dict(sorted(split_counts.items())),
        "class_labels": classes,
        "leaking_group_count": audit.get("leaking_group_count", 0),
        "leaking_audio_hash_count": audit.get("leaking_audio_hash_count", 0),
        "audit_report": str(manifest_path.parent / "feature_audit.json"),
    }


def train_classifier(
    feature_manifest: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 20261230,
    device_name: str = "auto",
    num_workers: int = 0,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Train V0.3 and optionally run one final test evaluation after model selection."""
    if epochs < 1 or batch_size < 1 or patience < 1 or num_workers < 0:
        raise ValueError("epochs, batch_size, and patience must be positive; num_workers non-negative.")
    manifest_path = Path(feature_manifest).resolve()
    preflight_report = run_training_preflight(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    records = payload["records"]
    classes = list(preflight_report["class_labels"])
    split_counts = Counter(str(record["split"]) for record in records)

    set_reproducibility(seed)
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

    train_data = LogMelDataset(manifest_path, "train", classes)
    validation_data = LogMelDataset(manifest_path, "validation", classes)
    test_data = LogMelDataset(manifest_path, "test", classes)

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)
    test_loader = DataLoader(test_data, shuffle=False, **loader_options)

    model = EnvironmentalCNN(num_classes=len(classes)).to(device)
    class_weights = calculate_class_weights(train_data, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "environmental_cnn_v03_best.pt"
    last_checkpoint_path = output / "environmental_cnn_v03_last.pt"
    history_path = output / "training_history.json"
    best_validation_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    try:
        from tqdm import tqdm
        epoch_iterator = tqdm(range(1, epochs + 1), desc="CAEVRIS training", unit="epoch")
    except ImportError:
        epoch_iterator = range(1, epochs + 1)

    for epoch in epoch_iterator:
        epoch_started = time.perf_counter()
        train_loss, _, _ = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer,
            description=f"Epoch {epoch}/{epochs} train",
        )
        validation_loss, validation_targets, validation_predictions = _run_epoch(
            model, validation_loader, criterion, device,
            description=f"Epoch {epoch}/{epochs} validation",
        )
        validation_metrics = calculate_metrics(
            validation_targets, validation_predictions, len(classes)
        )
        validation_f1 = float(validation_metrics["macro_f1"])
        scheduler.step(validation_f1)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_macro_f1": validation_f1,
            "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "class_labels": classes,
            "input_shape": [1, *EXPECTED_SHAPE],
            "model_version": "environmental-cnn-v0.3-eight-class",
            "epoch": epoch,
            "validation_macro_f1": validation_f1,
            "seed": seed,
        }
        temporary_last = last_checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary_last)
        temporary_last.replace(last_checkpoint_path)

        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            temporary_best = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary_best)
            temporary_best.replace(checkpoint_path)
        else:
            epochs_without_improvement += 1

        # Persist after checkpoint selection so best_epoch is current.
        _write_json(history_path, {"history": history, "best_epoch": best_epoch})

        if hasattr(epoch_iterator, "set_postfix"):
            epoch_iterator.set_postfix(
                train_loss=f"{train_loss:.4f}",
                val_loss=f"{validation_loss:.4f}",
                val_macro_f1=f"{validation_f1:.4f}",
                best_epoch=best_epoch,
            )
        if epochs_without_improvement >= patience:
            break

    # Load the best validation checkpoint. Test data is untouched during smoke runs.
    best_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = None
    confusion_path = None
    if evaluate_test:
        test_loss, test_targets, test_predictions = _run_epoch(
            model, test_loader, criterion, device, description="Final test evaluation",
        )
        test_metrics = calculate_metrics(test_targets, test_predictions, len(classes))
        test_metrics["per_class"] = {
            classes[int(index)]: values
            for index, values in test_metrics.pop("per_class_by_index").items()
        }
        test_metrics["loss"] = test_loss

        confusion_path = output / "confusion_matrix.csv"
        with confusion_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true_label/predicted_label", *classes])
            for label, row in zip(classes, test_metrics["confusion_matrix"]):
                writer.writerow([label, *row])

    train_counts = Counter(str(record["label"]) for record in train_data.records)
    report = {
        "schema_version": 1,
        "model": "EnvironmentalCNN",
        "model_version": "environmental-cnn-v0.3-eight-class",
        "device": str(device),
        "seed": seed,
        "hyperparameters": {
            "epochs_requested": epochs,
            "epochs_completed": len(history),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": patience,
            "selection_metric": "validation_macro_f1",
            "loss": "weighted_cross_entropy",
            "optimizer": "AdamW",
        },
        "class_labels": classes,
        "preflight": preflight_report,
        "split_counts": dict(sorted(split_counts.items())),
        "train_class_counts": dict(sorted(train_counts.items())),
        "class_weights": {
            label: float(class_weights[index].detach().cpu().item())
            for index, label in enumerate(classes)
        },
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "test_metrics": test_metrics,
        "test_evaluated": evaluate_test,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
        "confusion_matrix_csv": str(confusion_path) if confusion_path else None,
        "elapsed_seconds": time.perf_counter() - started,
        "evaluation_note": (
            "Test split evaluated once after validation-based checkpoint selection. "
            "Split is file-level; speaker independence is not guaranteed."
        ),
    }
    report_path = output / "training_report.json"
    _write_json(report_path, report)
    return {
        "status": "ok",
        "device": str(device),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "test_macro_f1": test_metrics["macro_f1"] if test_metrics else None,
        "test_balanced_accuracy": test_metrics["balanced_accuracy"] if test_metrics else None,
        "checkpoint": str(checkpoint_path),
        "report": str(report_path),
    }

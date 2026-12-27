"""Leakage-aware, class-balanced training for the environmental CNN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .model import LABELS


def _make_progress(iterable, *, desc: str, unit: str):
    """Wrap an iterable in tqdm, falling back to the original iterable."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, unit=unit, dynamic_ncols=True)


def _status(message: str) -> None:
    """Print a phase message without disrupting an active tqdm display."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        print(message, flush=True)
        return
    tqdm.write(message)


def load_feature_records(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load feature records and resolve feature paths relative to their manifest."""
    path = Path(manifest_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    items = payload.get("records", [])
    for item in _make_progress(items, desc="Reading feature manifest", unit="record"):
        label = item.get("label")
        if label not in LABELS:
            raise ValueError(f"Unsupported classifier label: {label!r}")
        feature_path = (path.parent / item["feature_path"]).resolve()
        if not feature_path.is_file():
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        records.append({**item, "resolved_feature_path": feature_path})
    if not records:
        raise ValueError("Feature manifest contains no records for the six configured classes.")
    return records


def validate_training_splits(records: list[dict[str, Any]]) -> dict[str, int]:
    """Require group-separated train, validation, and test partitions."""
    split_groups: dict[str, set[str]] = {
        "train": set(), "validation": set(), "test": set()
    }
    split_counts = {name: 0 for name in split_groups}
    for record in records:
        split = record.get("split")
        if split not in split_groups:
            raise ValueError(
                "Training is blocked: records must have train/validation/test splits. "
                "Unassigned single-session recordings cannot be used for evaluation."
            )
        split_counts[split] += 1
        split_groups[split].add(str(record["split_group"]))
    if any(not groups for groups in split_groups.values()):
        raise ValueError("Each of train, validation, and test must contain a recording group.")
    group_sets = list(split_groups.values())
    if (
        group_sets[0] & group_sets[1]
        or group_sets[0] & group_sets[2]
        or group_sets[1] & group_sets[2]
    ):
        raise ValueError("Data leakage: a recording group occurs in multiple splits.")
    if any(count == 0 for count in split_counts.values()):
        raise ValueError("Each split must contain at least one clip.")
    for split in split_groups:
        present = {r["label"] for r in records if r["split"] == split}
        missing = sorted(set(LABELS) - present)
        if missing:
            raise ValueError(f"{split} split is missing configured classes: {missing}")
    return split_counts


def _load_arrays(
    records: list[dict[str, Any]], split: str
) -> tuple[np.ndarray, np.ndarray]:
    """Load one split's feature tensors with per-file progress reporting."""
    selected = [record for record in records if record["split"] == split]
    features: list[np.ndarray] = []
    for record in _make_progress(
        selected, desc=f"Loading {split} features", unit="file"
    ):
        features.append(
            np.load(record["resolved_feature_path"], allow_pickle=False)
        )

    shapes = {array.shape for array in features}
    if len(shapes) != 1:
        raise ValueError(f"Feature shapes differ in {split}: {sorted(shapes)}")
    x = np.stack(features).astype(np.float32, copy=False)
    y = np.asarray([LABELS.index(record["label"]) for record in selected], dtype=np.int64)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite feature values found in {split}.")
    if x.ndim != 3 or x.shape[1] != 198 or x.shape[2] != 64:
        raise ValueError(
            f"Expected feature shape [samples, 198, 64] in {split}, got {x.shape}."
        )
    return x, y


def _classification_metrics(
    targets: np.ndarray, predictions: np.ndarray
) -> dict[str, Any]:
    """Calculate classification metrics over classes represented in targets."""
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        confusion[int(target), int(prediction)] += 1

    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    recall = np.divide(true_positive, support, out=np.zeros_like(support), where=support > 0)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(predicted), where=predicted > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(recall),
        where=(precision + recall) > 0,
    )
    total = int(confusion.sum())
    accuracy = float(true_positive.sum() / total) if total else 0.0
    present_classes = support > 0
    balanced_accuracy = float(recall[present_classes].mean()) if total else 0.0
    macro_f1 = float(f1[present_classes].mean()) if total else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion.tolist(),
        "evaluated_classes": [
            label for index, label in enumerate(LABELS) if present_classes[index]
        ],
    }


def _predict(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Run inference for a data loader and return target and predicted indices."""
    import torch

    predictions: list[int] = []
    targets: list[int] = []
    model.eval()
    with torch.no_grad():
        for batch_features, batch_targets in _make_progress(
            loader, desc="Evaluating test split", unit="batch"
        ):
            logits = model(batch_features.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(batch_targets.tolist())
    return np.asarray(targets, dtype=np.int64), np.asarray(predictions, dtype=np.int64)


def train_classifier(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Train a class-weighted CNN and save the best validation checkpoint."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError("PyTorch is required. Install with: uv sync --extra ml") from error

    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive.")

    _status("[1/6] Reading feature manifest...")
    records = load_feature_records(manifest_path)

    _status("[2/6] Validating split and uploader-group separation...")
    split_counts = validate_training_splits(records)
    _status(
        "[3/6] Loading feature arrays "
        f"(train={split_counts['train']:,}, "
        f"validation={split_counts['validation']:,}, "
        f"test={split_counts['test']:,})..."
    )
    train_x, train_y = _load_arrays(records, "train")
    val_x, val_y = _load_arrays(records, "validation")
    test_x, test_y = _load_arrays(records, "test")

    _status("[4/6] Fitting normalization on training data...")
    mean = train_x.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(train_x.std(axis=(0, 1), keepdims=True), 1e-5)
    train_x = np.ascontiguousarray((train_x - mean) / std, dtype=np.float32)
    val_x = np.ascontiguousarray((val_x - mean) / std, dtype=np.float32)
    test_x = np.ascontiguousarray((test_x - mean) / std, dtype=np.float32)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

    def make_loader(
        features: np.ndarray, targets: np.ndarray, shuffle: bool
    ) -> DataLoader:
        """Create a tensor-backed data loader for one partition."""
        tensors = TensorDataset(
            torch.from_numpy(features[:, None, :, :]),
            torch.from_numpy(targets),
        )
        return DataLoader(
            tensors,
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=selected_device.startswith("cuda"),
        )

    _status("[5/6] Initializing model, class weights and data loaders...")
    train_loader = make_loader(train_x, train_y, True)
    val_loader = make_loader(val_x, val_y, False)
    test_loader = make_loader(test_x, test_y, False)

    class_counts = np.bincount(train_y, minlength=len(LABELS))
    if np.any(class_counts == 0):
        missing = [LABELS[i] for i, count in enumerate(class_counts) if count == 0]
        raise ValueError(f"Training split is missing classes: {missing}")
    class_weights = len(train_y) / (len(LABELS) * class_counts.astype(np.float64))
    class_weights /= class_weights.mean()

    from .model import CNNConfig, build_cnn

    model = build_cnn(CNNConfig(n_mels=train_x.shape[-1], n_classes=len(LABELS)))
    model = model.to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=selected_device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    _status(f"[6/6] Training on {selected_device} for {epochs} epochs...")
    best_val_loss = float("inf")
    best_state = None
    history: list[dict[str, Any]] = []
    try:
        from tqdm.auto import trange
        progress = trange(
            epochs, desc="Training environmental CNN", unit="epoch", dynamic_ncols=True
        )
    except ImportError:
        progress = range(epochs)

    for epoch in progress:
        model.train()
        train_loss_total = 0.0
        train_seen = 0
        batch_progress = _make_progress(
            train_loader, desc=f"Epoch {epoch + 1}/{epochs} train", unit="batch"
        )
        for batch_features, batch_targets in batch_progress:
            batch_features = batch_features.to(selected_device, non_blocking=True)
            batch_targets = batch_targets.to(selected_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item()) * batch_targets.size(0)
            train_seen += batch_targets.size(0)

        model.eval()
        val_loss_total = 0.0
        val_seen = 0
        with torch.no_grad():
            for batch_features, batch_targets in _make_progress(
                val_loader, desc=f"Epoch {epoch + 1}/{epochs} validation", unit="batch"
            ):
                batch_features = batch_features.to(selected_device, non_blocking=True)
                batch_targets = batch_targets.to(selected_device, non_blocking=True)
                loss = criterion(model(batch_features), batch_targets)
                val_loss_total += float(loss.item()) * batch_targets.size(0)
                val_seen += batch_targets.size(0)

        train_loss = train_loss_total / max(train_seen, 1)
        val_loss = val_loss_total / max(val_seen, 1)
        history.append(
            {"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss}
        )
        if hasattr(progress, "set_postfix"):
            progress.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(selected_device)

    test_targets, test_predictions = _predict(model, test_loader, selected_device)
    test_metrics = _classification_metrics(test_targets, test_predictions)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / "environmental_cnn.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "labels": list(LABELS),
            "n_mels": int(train_x.shape[-1]),
            "normalization_mean": mean.astype(np.float32),
            "normalization_std": std.astype(np.float32),
            "class_weights": class_weights.astype(np.float32),
            "seed": seed,
        },
        checkpoint_path,
    )
    report = {
        "model": "EnvironmentalCNN",
        "model_version": "environmental-cnn-v0.1-six-class",
        "device": selected_device,
        "split_counts": split_counts,
        "class_labels": list(LABELS),
        "train_class_counts": {
            label: int(class_counts[index]) for index, label in enumerate(LABELS)
        },
        "class_weights": {
            label: float(class_weights[index]) for index, label in enumerate(LABELS)
        },
        "best_validation_loss": best_val_loss,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "warning": (
            "FSD50K-derived baseline. Evaluate real-world recordings separately; "
            "dataset labels and class balance limit generalization."
        ),
    }
    (destination / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def run_model_smoke_test(*, device: str = "auto", seed: int = 42) -> dict[str, Any]:
    """Run a synthetic forward/backward pass without using or modifying real data."""
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("PyTorch is required. Install with: uv sync --extra ml") from error

    from .model import CNNConfig, build_cnn

    torch.manual_seed(seed)
    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
    model = build_cnn(CNNConfig()).to(selected_device)
    inputs = torch.randn(4, 1, 198, 64, device=selected_device)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=selected_device)
    logits = model(inputs)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()
    return {
        "status": "ok",
        "device": selected_device,
        "input_shape": list(inputs.shape),
        "output_shape": list(logits.shape),
        "loss": float(loss.item()),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "labels": list(LABELS),
    }

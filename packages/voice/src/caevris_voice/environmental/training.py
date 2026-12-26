"""Leakage-aware training and evaluation helpers for the environmental CNN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import LABELS


def load_feature_records(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load feature records and resolve feature paths relative to their manifest."""
    path = Path(manifest_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for item in payload.get("records", []):
        feature_path = (path.parent / item["feature_path"]).resolve()
        if not feature_path.is_file():
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        label = item.get("label")
        if label not in LABELS:
            raise ValueError(f"Unsupported classifier label: {label!r}")
        records.append({**item, "resolved_feature_path": feature_path})
    if not records:
        raise ValueError("Feature manifest contains no records.")
    return records


def validate_training_splits(records: list[dict[str, Any]]) -> dict[str, int]:
    """Require group-separated train, validation, and test partitions."""
    split_groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    split_counts = {name: 0 for name in split_groups}
    for record in records:
        split = record.get("split")
        if split not in split_groups:
            raise ValueError(
                "Training is blocked: records must have train/validation/test splits. "
                "The current single-session pilot is correctly marked 'unassigned'."
            )
        split_counts[split] += 1
        split_groups[split].add(str(record["split_group"]))
    if any(not groups for groups in split_groups.values()):
        raise ValueError("Each of train, validation, and test must contain a recording group.")
    group_sets = list(split_groups.values())
    if (group_sets[0] & group_sets[1]) or (group_sets[0] & group_sets[2]) or (group_sets[1] & group_sets[2]):
        raise ValueError("Data leakage: a recording group occurs in multiple splits.")
    if any(count == 0 for count in split_counts.values()):
        raise ValueError("Each split must contain at least one clip.")
    train_labels = {r["label"] for r in records if r["split"] == "train"}
    validation_labels = {r["label"] for r in records if r["split"] == "validation"}
    if len(train_labels) < 2:
        raise ValueError("At least two classes are required in the training split.")
    if not validation_labels:
        raise ValueError("Validation split contains no labelled examples.")
    return split_counts


def _load_arrays(records: list[dict[str, Any]], split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load feature tensors and integer class targets for one data partition."""
    selected = [record for record in records if record["split"] == split]
    features = [np.load(record["resolved_feature_path"], allow_pickle=False) for record in selected]
    shapes = {array.shape for array in features}
    if len(shapes) != 1:
        raise ValueError(f"Feature shapes differ in {split}: {sorted(shapes)}")
    x = np.stack(features).astype(np.float32)
    y = np.asarray([LABELS.index(record["label"]) for record in selected], dtype=np.int64)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite feature values found in {split}.")
    return x, y


def train_classifier(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Train the CNN and save the best validation checkpoint and evaluation report."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError("PyTorch is required. Install with: uv sync --extra ml") from error

    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive.")

    records = load_feature_records(manifest_path)
    split_counts = validate_training_splits(records)
    train_x, train_y = _load_arrays(records, "train")
    val_x, val_y = _load_arrays(records, "validation")
    test_x, test_y = _load_arrays(records, "test")

    # Statistics are fitted on training data only to prevent validation/test leakage.
    mean = train_x.mean(axis=(0, 1), keepdims=True)
    std = train_x.std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-5)
    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std
    test_x = (test_x - mean) / std

    torch.manual_seed(seed)
    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

    def make_loader(features: np.ndarray, targets: np.ndarray, shuffle: bool):
        """Create a tensor-backed data loader for one partition."""
        tensors = TensorDataset(
            torch.from_numpy(features[:, None, :, :]),
            torch.from_numpy(targets),
        )
        return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle)

    from .model import CNNConfig, build_cnn

    model = build_cnn(CNNConfig(n_mels=train_x.shape[-1])).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(train_x, train_y, True)
    val_loader = make_loader(val_x, val_y, False)
    best_val_loss = float("inf")
    best_state = None
    history = []

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        train_seen = 0
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(selected_device)
            batch_targets = batch_targets.to(selected_device)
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
            for batch_features, batch_targets in val_loader:
                batch_features = batch_features.to(selected_device)
                batch_targets = batch_targets.to(selected_device)
                loss = criterion(model(batch_features), batch_targets)
                val_loss_total += float(loss.item()) * batch_targets.size(0)
                val_seen += batch_targets.size(0)
        train_loss = train_loss_total / max(train_seen, 1)
        val_loss = val_loss_total / max(val_seen, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    test_loader = make_loader(test_x, test_y, False)
    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for batch_features, batch_targets in test_loader:
            logits = model(batch_features.to(selected_device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(batch_targets.tolist())

    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        confusion[target, prediction] += 1
    accuracy = float(np.mean(np.asarray(targets) == np.asarray(predictions)))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / "environmental_cnn.pt"
    torch.save({
        "model_state_dict": best_state,
        "labels": list(LABELS),
        "n_mels": int(train_x.shape[-1]),
        "normalization_mean": mean.astype(np.float32),
        "normalization_std": std.astype(np.float32),
        "seed": seed,
    }, checkpoint_path)
    report = {
        "model": "EnvironmentalCNN",
        "device": selected_device,
        "split_counts": split_counts,
        "class_labels": list(LABELS),
        "test_accuracy": accuracy,
        "confusion_matrix": confusion.tolist(),
        "history": history,
        "checkpoint": str(checkpoint_path),
        "warning": "Prototype training pipeline; metrics are meaningful only with representative, independently recorded data.",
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
    }

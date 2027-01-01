"""Error analysis for CAEVRIS EnvironmentalCNN V0.3.

Re-runs the held-out test split with the validation-selected checkpoint and
exports per-sample predictions, confusion-pair summaries, and Log-Mel plots.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from caevris_voice.environmental.model_v03 import EnvironmentalCNN

EXPECTED_SHAPE = (198, 64)


class ErrorAnalysisDataset(Dataset):
    """Load validated Log-Mel features and retain their source manifest records."""

    def __init__(self, manifest_path: Path, classes: list[str], split: str) -> None:
        """Read the manifest and resolve feature paths for the requested split."""
        self.manifest_path = manifest_path.resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError("Feature manifest must contain a records list.")

        self.classes = list(classes)
        self.class_to_index = {name: index for index, name in enumerate(self.classes)}
        self.records = [record for record in records if record.get("split") == split]
        if not self.records:
            raise ValueError(f"No records found for split {split!r}.")

        unknown = sorted({str(row.get("label")) for row in self.records} - set(self.classes))
        if unknown:
            raise ValueError(f"Unknown labels in {split}: {unknown}")

        root = self.manifest_path.parent
        configured_base = payload.get("feature_path_base")
        self.feature_path_base = (
            Path(str(configured_base)).expanduser().resolve()
            if configured_base else root
        )
        configured_root = payload.get("feature_root")
        self.feature_root = (
            Path(str(configured_root)).expanduser().resolve()
            if configured_root else self.feature_path_base
        )
        if not self.feature_path_base.is_dir():
            raise ValueError(f"feature_path_base does not exist: {self.feature_path_base}")
        if not self.feature_root.is_dir():
            raise ValueError(f"feature_root does not exist: {self.feature_root}")

    def __len__(self) -> int:
        """Return the number of records in the selected split."""
        return len(self.records)

    def resolve_feature_path(self, record: dict[str, Any]) -> Path:
        """Resolve one feature path and enforce the configured feature-root boundary."""
        candidate = Path(str(record["feature_path"])).expanduser()
        path = candidate.resolve() if candidate.is_absolute() else (
            self.feature_path_base / candidate
        ).resolve()
        try:
            path.relative_to(self.feature_root)
        except ValueError as exc:
            raise ValueError(
                f"{record.get('record_id')}: feature path escapes feature_root: {path}"
            ) from exc
        return path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load one finite float32 Log-Mel feature and return its target index."""
        record = self.records[index]
        path = self.resolve_feature_path(record)
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature for {record.get('record_id')}: {path}")
        array = np.load(path, allow_pickle=False)
        if array.dtype != np.float32 or array.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"{record.get('record_id')}: expected float32 {EXPECTED_SHAPE}, "
                f"got {array.dtype} {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{record.get('record_id')}: feature contains non-finite values.")
        tensor = torch.from_numpy(np.ascontiguousarray(array[None, ...]))
        return tensor, self.class_to_index[str(record["label"])]


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[EnvironmentalCNN, list[str], dict[str, Any]]:
    """Load the V0.3 checkpoint and reconstruct its class ordering."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint.get("class_labels")
    state = checkpoint.get("model_state_dict")
    if not isinstance(classes, list) or len(classes) < 2 or not isinstance(state, dict):
        raise ValueError("Checkpoint is missing class_labels or model_state_dict.")
    model = EnvironmentalCNN(num_classes=len(classes))
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, [str(value) for value in classes], checkpoint


def infer_dataset(
    model: torch.nn.Module,
    dataset: ErrorAnalysisDataset,
    device: torch.device,
    batch_size: int,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Run batched inference and return predictions joined to source metadata."""
    indices = list(range(len(dataset)))
    if max_samples is not None:
        indices = indices[:max_samples]
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    predictions: list[dict[str, Any]] = []
    try:
        from tqdm import tqdm
        iterator = tqdm(loader, desc="Error analysis inference", unit="batch")
    except ImportError:
        iterator = loader

    offset = 0
    with torch.inference_mode():
        for features, targets in iterator:
            logits = model(features.to(device))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            target_values = targets.numpy()
            for row_index, (target_index, probs) in enumerate(zip(target_values, probabilities)):
                record = dataset.records[indices[offset + row_index]]
                predicted_index = int(np.argmax(probs))
                top_indices = np.argsort(probs)[::-1][: min(3, len(dataset.classes))]
                predictions.append({
                    "record": record,
                    "true_index": int(target_index),
                    "predicted_index": predicted_index,
                    "confidence": float(probs[predicted_index]),
                    "true_probability": float(probs[int(target_index)]),
                    "top_predictions": [
                        {"label": dataset.classes[int(index)], "probability": float(probs[index])}
                        for index in top_indices
                    ],
                })
            offset += len(target_values)
    return predictions


def write_predictions_csv(path: Path, rows: list[dict[str, Any]], classes: list[str]) -> None:
    """Write all test predictions and their source provenance to CSV."""
    fields = [
        "record_id", "true_label", "predicted_label", "correct", "confidence",
        "true_probability", "top_1", "top_1_probability", "top_2",
        "top_2_probability", "top_3", "top_3_probability", "source_dataset",
        "source_dataset_id", "split_group", "source_audio_path", "feature_path",
        "source_audio_sha256", "license", "attribution",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            record = item["record"]
            top = item["top_predictions"]
            writer.writerow({
                "record_id": record.get("record_id", ""),
                "true_label": classes[item["true_index"]],
                "predicted_label": classes[item["predicted_index"]],
                "correct": item["true_index"] == item["predicted_index"],
                "confidence": f"{item['confidence']:.8f}",
                "true_probability": f"{item['true_probability']:.8f}",
                "top_1": top[0]["label"] if len(top) > 0 else "",
                "top_1_probability": f"{top[0]['probability']:.8f}" if len(top) > 0 else "",
                "top_2": top[1]["label"] if len(top) > 1 else "",
                "top_2_probability": f"{top[1]['probability']:.8f}" if len(top) > 1 else "",
                "top_3": top[2]["label"] if len(top) > 2 else "",
                "top_3_probability": f"{top[2]['probability']:.8f}" if len(top) > 2 else "",
                "source_dataset": record.get("source_dataset", ""),
                "source_dataset_id": record.get("source_dataset_id", ""),
                "split_group": record.get("split_group", ""),
                "source_audio_path": record.get("source_audio_path", ""),
                "feature_path": record.get("feature_path", ""),
                "source_audio_sha256": record.get("source_audio_sha256", ""),
                "license": record.get("license", ""),
                "attribution": record.get("attribution", ""),
            })


def save_spectrogram(feature_path: Path, destination: Path, title: str) -> bool:
    """Save a Log-Mel feature visualization; return False if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    values = np.load(feature_path, allow_pickle=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 3.2))
    axis.imshow(values.T, origin="lower", aspect="auto", interpolation="nearest")
    axis.set_title(title)
    axis.set_xlabel("Time frame (10 ms hop)")
    axis.set_ylabel("Mel bin")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)
    return True


def build_report(
    output_dir: Path,
    dataset: ErrorAnalysisDataset,
    predictions: list[dict[str, Any]],
    classes: list[str],
    checkpoint: dict[str, Any],
    examples_per_pair: int,
    split: str,
) -> dict[str, Any]:
    """Export confusion summaries, error CSV, per-pair plots, and an HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    pair_rows: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in predictions:
        true_index = item["true_index"]
        predicted_index = item["predicted_index"]
        matrix[true_index, predicted_index] += 1
        if true_index != predicted_index:
            pair_rows[(true_index, predicted_index)].append(item)

    total = len(predictions)
    correct = int(np.trace(matrix))
    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(classes):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support, "precision": precision, "recall": recall, "f1": f1,
        }

    confusion_path = output_dir / "confusion_matrix.csv"
    with confusion_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_label/predicted_label", *classes])
        for label, row in zip(classes, matrix.tolist()):
            writer.writerow([label, *row])

    predictions_path = output_dir / "all_predictions.csv"
    write_predictions_csv(predictions_path, predictions, classes)
    errors_path = output_dir / "misclassified_samples.csv"
    write_predictions_csv(errors_path, [item for item in predictions if item["true_index"] != item["predicted_index"]], classes)

    sorted_pairs = sorted(pair_rows.items(), key=lambda entry: len(entry[1]), reverse=True)
    pair_summaries = []
    html_sections = []
    plot_count = 0
    for (true_index, predicted_index), examples in sorted_pairs:
        examples = sorted(examples, key=lambda item: item["confidence"], reverse=True)
        pair_dir = output_dir / "spectrograms"
        pair_name = f"{classes[true_index]}__as__{classes[predicted_index]}"
        example_html = []
        saved = 0
        for number, item in enumerate(examples[:examples_per_pair], start=1):
            record = item["record"]
            raw_feature = dataset.resolve_feature_path(record)
            image_name = f"{true_index:02d}_{predicted_index:02d}_{number:02d}_{record.get('record_id','sample')}.png"
            image_path = pair_dir / image_name
            made = save_spectrogram(
                raw_feature,
                image_path,
                f"{classes[true_index]} predicted as {classes[predicted_index]} | "
                f"{record.get('record_id', '')} | p={item['confidence']:.3f}",
            )
            if made:
                saved += 1
                plot_count += 1
                image_rel = image_path.relative_to(output_dir).as_posix()
                example_html.append(
                    f'<figure><img src="{html.escape(image_rel)}" loading="lazy">'
                    f'<figcaption>{html.escape(str(record.get("record_id", "")))} · '
                    f'confidence {item["confidence"]:.3f}<br>'
                    f'source: {html.escape(str(record.get("source_dataset", "")))} · '
                    f'{html.escape(str(record.get("source_dataset_id", "")))}<br>'
                    f'audio: <code>{html.escape(str(record.get("source_audio_path", "")))}</code>'
                    f'</figcaption></figure>'
                )
        pair_summaries.append({
            "true_label": classes[true_index],
            "predicted_label": classes[predicted_index],
            "count": len(pair_rows[(true_index, predicted_index)]),
            "examples_plotted": saved,
        })
        html_sections.append(
            f"<section><h2>{html.escape(classes[true_index])} → "
            f"{html.escape(classes[predicted_index])} ({len(examples)} samples)</h2>"
            f"<div class='samples'>{''.join(example_html) or '<p>matplotlib not installed; no plots generated.</p>'}</div></section>"
        )

    summary = {
        "model_version": checkpoint.get("model_version", "unknown"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_validation_macro_f1": checkpoint.get("validation_macro_f1"),
        "split": split,
        "samples_evaluated": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "error_count": total - correct,
        "classes": classes,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_pairs": pair_summaries,
        "plots_created": plot_count,
        "source_audio_paths_available": sum(
            bool(item["record"].get("source_audio_path")) for item in predictions
        ),
        "note": (
            "The images are Log-Mel feature plots (not raw-waveform spectrograms). "
            "Audio paths and source metadata are copied from the feature manifest. "
            f"The {split} split is evaluated for diagnosis; this does not change model weights."
        ),
    }
    summary_path = output_dir / "error_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    class_rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{values['support']}</td>"
        f"<td>{values['precision']:.3f}</td><td>{values['recall']:.3f}</td>"
        f"<td>{values['f1']:.3f}</td></tr>"
        for label, values in per_class.items()
    )
    pair_rows_html = "".join(
        f"<tr><td>{html.escape(pair['true_label'])}</td>"
        f"<td>{html.escape(pair['predicted_label'])}</td><td>{pair['count']}</td>"
        f"<td>{pair['examples_plotted']}</td></tr>" for pair in pair_summaries
    )
    report_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CAEVRIS V0.3 Error Analysis</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #ccc;padding:.45rem;text-align:left}}
.samples{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}}
figure{{margin:0;border:1px solid #ddd;padding:.5rem;overflow-wrap:anywhere}}img{{width:100%;height:auto}}
code{{font-size:.85em}}section{{margin:2rem 0;border-top:1px solid #ddd;padding-top:1rem}}
</style></head><body>
<h1>CAEVRIS EnvironmentalCNN V0.3 – Error Analysis</h1>
<p>Evaluated {total} test samples; {correct} correct; {total-correct} misclassified.
Accuracy: {correct/total:.2%}.</p>
<p>Checkpoint epoch: {html.escape(str(checkpoint.get('epoch')))}.
Validation Macro-F1: {float(checkpoint.get('validation_macro_f1', 0)):.2%}.</p>
<h2>Per-class metrics</h2><table><tr><th>Class</th><th>Support</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{class_rows}</table>
<h2>Most frequent confusion pairs</h2><table><tr><th>True class</th><th>Predicted class</th><th>Count</th><th>Plots</th></tr>{pair_rows_html}</table>
{''.join(html_sections)}
<p>Plots show the saved 198×64 Log-Mel feature arrays. Audio source paths and dataset identifiers are recorded in all_predictions.csv and misclassified_samples.csv.</p>
</body></html>"""
    html_path = output_dir / "error_analysis_report.html"
    html_path.write_text(report_html, encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    summary["html_report"] = str(html_path)
    summary["all_predictions_csv"] = str(predictions_path)
    summary["misclassified_csv"] = str(errors_path)
    summary["confusion_matrix_csv"] = str(confusion_path)
    return summary


def main() -> int:
    """Parse CLI arguments, run inference, and write the diagnostic report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/environmental_v03_error_analysis"))
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--examples-per-pair", type=int, default=8)
    args = parser.parse_args()

    if args.batch_size < 1 or args.examples_per_pair < 0:
        parser.error("--batch-size must be positive and --examples-per-pair non-negative.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model, classes, checkpoint = load_checkpoint(args.checkpoint, device)
    dataset = ErrorAnalysisDataset(args.feature_manifest, classes, args.split)
    predictions = infer_dataset(model, dataset, device, args.batch_size, args.max_samples)
    summary = build_report(
        args.output_dir.resolve(), dataset, predictions, classes, checkpoint,
        args.examples_per_pair, args.split,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

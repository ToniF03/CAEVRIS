#!/usr/bin/env python
"""
Run an independent audio audit of CAEVRIS EnvironmentalCNN review samples.

The audit uses:
- LAION CLAP through Hugging Face Transformers for text-audio similarity.
- PANNs CNN14 through panns_inference for AudioSet event tagging (optional).

It does not modify CAEVRIS data, labels, predictions, or model weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


CLASS_PROMPTS = {
    "animal_sound": [
        "The sound of an animal vocalizing.",
        "The sound of birds chirping or singing.",
        "The sound of a dog barking or a cat meowing.",
        "The sound of wildlife or insects.",
    ],
    "background_noise": [
        "Steady background noise or room ambience.",
        "Broadband static, hiss, or environmental background noise.",
        "Low-level recording noise with no distinct foreground event.",
    ],
    "environmental_sound": [
        "An environmental sound in an outdoor or indoor setting.",
        "The sound of wind, rain, water, or weather.",
        "Ambient environmental sounds such as footsteps or rustling.",
    ],
    "human_speech": [
        "A person speaking intelligible words.",
        "A single person talking in a conversational voice.",
        "A voice delivering spoken language, not singing.",
    ],
    "human_vocalization": [
        "A human vocalization such as laughter, crying, screaming, or breathing.",
        "People laughing, cheering, shouting, or making nonverbal vocal sounds.",
        "Human voices making expressive sounds rather than ordinary speech.",
    ],
    "impact_sound": [
        "A short impact, hit, knock, bang, or crash.",
        "Objects colliding, dropping, tapping, or striking a surface.",
        "A sequence of percussive impacts or sharp transients.",
    ],
    "mechanical_sound": [
        "A machine or mechanical device operating.",
        "An engine, motor, fan, pump, or appliance running.",
        "A vehicle, mechanism, tool, alarm, bell, or machine moving.",
    ],
    "music_sound": [
        "Music being played or recorded.",
        "A musical instrument playing a melody or rhythm.",
        "A drum, percussion instrument, or other instrument being played musically.",
    ],
}

TARGET_SAMPLE_RATE = 48_000
PANN_SAMPLE_RATE = 32_000


def load_audio(path: Path, target_rate: int) -> np.ndarray:
    """Load an audio file as finite mono float32 samples at the requested rate."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != target_rate:
        divisor = math.gcd(int(sample_rate), int(target_rate))
        mono = resample_poly(
            mono, target_rate // divisor, sample_rate // divisor
        ).astype(np.float32, copy=False)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    peak = float(np.max(np.abs(mono)))
    if peak > 1.0:
        mono = mono / peak
    return np.ascontiguousarray(mono, dtype=np.float32)


def softmax(values: np.ndarray) -> np.ndarray:
    """Convert arbitrary scores to a numerically stable probability-like vector."""
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def load_review_rows(csv_path: Path, audio_root: Path) -> list[dict[str, Any]]:
    """Load review metadata and resolve each copied audio path safely."""
    rows: list[dict[str, Any]] = []
    root = audio_root.resolve()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            relative = Path(row["copied_audio"])
            path = (csv_path.parent / relative).resolve()
            if root not in path.parents:
                raise ValueError(f"Audio path escapes review folder: {relative}")
            if not path.is_file():
                raise FileNotFoundError(path)
            row["resolved_audio"] = str(path)
            rows.append(row)
    if not rows:
        raise ValueError(f"No review rows found in {csv_path}")
    return rows


def run_clap(rows: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    """Score each recording against authored text prompts using LAION CLAP."""
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
    except ImportError as error:
        raise RuntimeError(
            "CLAP dependencies missing. Install: uv add transformers"
        ) from error

    model_name = "laion/clap-htsat-unfused"
    processor = ClapProcessor.from_pretrained(model_name)
    model = ClapModel.from_pretrained(model_name).to(device)
    model.eval()

    labels = list(CLASS_PROMPTS)
    prompts = [prompt for label in labels for prompt in CLASS_PROMPTS[label]]
    prompt_to_label = [
        label for label in labels for _ in CLASS_PROMPTS[label]
    ]
    text_inputs = processor(
        text=prompts, padding=True, return_tensors="pt"
    ).to(device)

    def extract_feature_tensor(output: Any) -> Any:
        """Extract the pooled embedding tensor across Transformers output versions."""
        if isinstance(output, torch.Tensor):
            return output
        for attribute in ("pooler_output", "text_embeds", "audio_embeds"):
            value = getattr(output, attribute, None)
            if isinstance(value, torch.Tensor):
                return value
        if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
            return output[0]
        raise TypeError(
            "Could not extract pooled embedding tensor from "
            f"{type(output).__name__}; available fields: "
            f"{getattr(output, 'keys', lambda: [])()}"
        )

    with torch.inference_mode():
        text_output = model.get_text_features(**text_inputs)
        text_features = extract_feature_tensor(text_output)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

    results: list[dict[str, Any]] = []
    try:
        from tqdm import tqdm
        iterator = tqdm(rows, desc="CLAP audio audit", unit="file")
    except ImportError:
        iterator = rows

    for index, row in enumerate(iterator, 1):
        audio = load_audio(Path(row["resolved_audio"]), TARGET_SAMPLE_RATE)
        audio_inputs = processor(
            audio=audio,
            sampling_rate=TARGET_SAMPLE_RATE,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            audio_output = model.get_audio_features(**audio_inputs)
            audio_features = extract_feature_tensor(audio_output)
            audio_features = torch.nn.functional.normalize(audio_features, dim=-1)
            similarities = (audio_features @ text_features.T).squeeze(0)
        prompt_scores = similarities.detach().cpu().numpy()

        class_scores: dict[str, float] = {}
        for label in labels:
            values = [
                float(prompt_scores[i])
                for i, prompt_label in enumerate(prompt_to_label)
                if prompt_label == label
            ]
            class_scores[label] = float(np.mean(values))

        ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
        results.append({
            "review_id": row["review_id"],
            "record_id": row["record_id"],
            "clap_top1": ranked[0][0],
            "clap_top1_similarity": ranked[0][1],
            "clap_top2": ranked[1][0],
            "clap_top2_similarity": ranked[1][1],
            "clap_class_scores": json.dumps(class_scores, ensure_ascii=False),
        })
        if not hasattr(iterator, "set_description") and index % 10 == 0:
            print(f"CLAP processed {index}/{len(rows)} files", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def run_panns(rows: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    """Run PANNs CNN14 and retain its strongest AudioSet event tags."""
    try:
        import torch
        from panns_inference import AudioTagging, labels
    except ImportError as error:
        raise RuntimeError(
            "PANNs dependency missing. Install: uv add panns-inference"
        ) from error

    checkpoint_path = (
        Path.home()
        / "panns_data"
        / "Cnn14_mAP=0.431.converted.pth"
    )

    model = AudioTagging(
        checkpoint_path=str(checkpoint_path),
        device=device,
    )
    results: list[dict[str, Any]] = []
    try:
        from tqdm import tqdm
        iterator = tqdm(rows, desc="PANNs audio audit", unit="file")
    except ImportError:
        iterator = rows

    for index, row in enumerate(iterator, 1):
        audio = load_audio(Path(row["resolved_audio"]), PANN_SAMPLE_RATE)
        
        with torch.inference_mode():
            # Ensure minimum input duration for Cnn14.
            MIN_DURATION_SECONDS = 1.0
            SAMPLE_RATE = 32000

            min_samples = int(MIN_DURATION_SECONDS * SAMPLE_RATE)

            if len(audio) < min_samples:
                audio = np.pad(
                    audio,
                    (0, min_samples - len(audio)),
                    mode="constant",
                )

            clipwise_output, _ = model.inference(audio[None, :])
        
        duration = len(audio) / SAMPLE_RATE

        if duration < MIN_DURATION_SECONDS:
            print(
                f"[PANNs] Short audio padded: "
                f"{row.get('filename', 'unknown')} "
                f"({duration:.3f}s)"
            )
        scores = np.asarray(clipwise_output).reshape(-1)
        top_indices = np.argsort(scores)[::-1][:10]
        top_tags = [
            {"tag": str(labels[int(i)]), "score": float(scores[int(i)])}
            for i in top_indices
        ]
        results.append({
            "review_id": row["review_id"],
            "record_id": row["record_id"],
            "panns_top_tags": json.dumps(top_tags, ensure_ascii=False),
            "panns_top1_tag": top_tags[0]["tag"],
            "panns_top1_score": top_tags[0]["score"],
        })
        if not hasattr(iterator, "set_description") and index % 10 == 0:
            print(f"PANNs processed {index}/{len(rows)} files", flush=True)
    return results


def write_outputs(
    rows: list[dict[str, Any]],
    clap_results: list[dict[str, Any]],
    panns_results: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    """Merge independent model outputs with original review metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clap_by_id = {row["review_id"]: row for row in clap_results}
    panns_by_id = {row["review_id"]: row for row in panns_results}

    merged: list[dict[str, Any]] = []
    for row in rows:
        result = dict(row)
        result.pop("resolved_audio", None)
        result.update(clap_by_id.get(row["review_id"], {}))
        result.update(panns_by_id.get(row["review_id"], {}))
        clap_label = result.get("clap_top1")
        panns_tag = str(result.get("panns_top_tags", "")).lower()
        true_label = row["true_label"]
        predicted_label = row["predicted_label"]
        if clap_label == true_label:
            verdict = "independent_supports_true_label"
        elif clap_label == predicted_label:
            verdict = "independent_supports_caevris_prediction"
        else:
            verdict = "independent_disagrees_with_both_or_ambiguous"
        result["automatic_audit_hint"] = verdict
        result["panns_tag_text"] = panns_tag
        merged.append(result)

    csv_path = output_dir / "automated_audio_audit.csv"
    fieldnames = list(dict.fromkeys(key for row in merged for key in row))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    summary = {
        "samples": len(merged),
        "clap_enabled": bool(clap_results),
        "panns_enabled": bool(panns_results),
        "automatic_audit_hints": {
            hint: sum(row["automatic_audit_hint"] == hint for row in merged)
            for hint in sorted({row["automatic_audit_hint"] for row in merged})
        },
        "caution": (
            "Model agreement is evidence, not ground truth. CLAP similarities are "
            "not calibrated probabilities; PANNs tags are AudioSet labels and "
            "must be interpreted as supporting signals only."
        ),
    }
    (output_dir / "automated_audio_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"outputs": [str(csv_path), str(output_dir / "automated_audio_audit_summary.json")],
                      "summary": summary}, indent=2, ensure_ascii=False))


def main() -> None:
    """Parse arguments and run selected independent audio models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--models", default="clap,panns",
                        help="Comma-separated subset: clap,panns")
    args = parser.parse_args()

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is required.") from error
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false.")

    rows = load_review_rows(args.review_csv, args.review_csv.parent / "audio")
    selected = {name.strip().lower() for name in args.models.split(",") if name.strip()}
    unknown = selected - {"clap", "panns"}
    if unknown or not selected:
        raise ValueError(f"Unsupported model selection: {sorted(unknown)}")

    clap_results = run_clap(rows, device) if "clap" in selected else []
    panns_results = run_panns(rows, device) if "panns" in selected else []
    write_outputs(rows, clap_results, panns_results, args.output_dir)


if __name__ == "__main__":
    main()

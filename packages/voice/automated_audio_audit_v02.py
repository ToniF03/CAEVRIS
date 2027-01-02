#!/usr/bin/env python
"""
Run a three-way independent audit of CAEVRIS EnvironmentalCNN review samples.

Models:
- CAEVRIS: existing true_label and predicted_label fields from the review CSV.
- CLAP: text/audio similarity against the eight authored CAEVRIS class prompts.
- PANNs CNN14: AudioSet event tags, mapped through explicit keyword rules.

The script never changes source labels, predictions, audio, or model weights.
All independent model outputs and audit decisions are written to new files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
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
DEFAULT_PANNS_CHECKPOINT = (
    Path.home() / "panns_data" / "Cnn14_mAP=0.431.converted.pth"
)

# Explicit AudioSet -> CAEVRIS mapping.
# Exact aliases are preferred. Regex rules are deliberately conservative.
# Tags that describe a room/context or have multiple plausible meanings remain unmapped.
PANNS_EXACT_MAP: dict[str, str] = {
    "electric shaver, electric razor": "mechanical_sound",
    "electric toothbrush": "mechanical_sound",
    "microwave oven": "mechanical_sound",
    "printer": "mechanical_sound",
    "cash register": "mechanical_sound",
    "sewing machine": "mechanical_sound",
    "power tool": "mechanical_sound",
    "drill": "mechanical_sound",
    "tools": "mechanical_sound",
    "mechanisms": "mechanical_sound",
    "ratchet, pawl": "mechanical_sound",
    "gears": "mechanical_sound",
    "camera": "mechanical_sound",
    "clock": "mechanical_sound",
    "alarm clock": "mechanical_sound",
    "tick-tock": "mechanical_sound",
    "tick": "mechanical_sound",
    "bicycle bell": "mechanical_sound",
    "telephone bell ringing": "mechanical_sound",
    "ringtone": "mechanical_sound",
    "alarm": "mechanical_sound",
    "vehicle": "mechanical_sound",
    "car": "mechanical_sound",
    "engine": "mechanical_sound",
    "mechanical fan": "mechanical_sound",
    "gargling": "human_vocalization",
    "sneeze": "human_vocalization",
    "wheeze": "human_vocalization",
    "throat clearing": "human_vocalization",
    "burping, eructation": "human_vocalization",
    "snoring": "human_vocalization",
    "breathing": "human_vocalization",
    "laughter": "human_vocalization",
    "giggle": "human_vocalization",
    "crying, sobbing": "human_vocalization",
    "scream": "human_vocalization",
    "chop": "impact_sound",
    "hammer": "impact_sound",
    "coin (dropping)": "impact_sound",
    "finger snapping": "impact_sound",
    "gunshot, gunfire": "impact_sound",
    "bang": "impact_sound",
    "knock": "impact_sound",
    "crash": "impact_sound",
    "impact": "impact_sound",
    "plop": "impact_sound",
    "music": "music_sound",
    "musical instrument": "music_sound",
    "singing": "music_sound",
    "song": "music_sound",
    "guitar": "music_sound",
    "piano": "music_sound",
    "drum": "music_sound",
    "percussion": "music_sound",
    "violin": "music_sound",
    "harp": "music_sound",
    "flute": "music_sound",
    "saxophone": "music_sound",
    "trumpet": "music_sound",
    "tambourine": "music_sound",
    "maraca": "music_sound",
    "rattle (instrument)": "music_sound",
    "scratching (performance technique)": "music_sound",
    "white noise": "background_noise",
    "pink noise": "background_noise",
    "brown noise": "background_noise",
    "silence": "background_noise",
    "static": "background_noise",
    "wind": "environmental_sound",
    "rain": "environmental_sound",
    "water": "environmental_sound",
    "wave": "environmental_sound",
    "thunder": "environmental_sound",
    "fire": "environmental_sound",
    "wind chime": "environmental_sound",
    "footstep": "environmental_sound",
    "rustle": "environmental_sound",
    "stream": "environmental_sound",
    "waterfall": "environmental_sound",
    "animal": "animal_sound",
    "bird": "animal_sound",
    "goose": "animal_sound",
    "duck": "animal_sound",
    "dog": "animal_sound",
    "cat": "animal_sound",
    "insect": "animal_sound",
    "crow": "animal_sound",
    "rooster": "animal_sound",
    "frog": "animal_sound",
    "whale": "animal_sound",
    "cricket": "animal_sound",
    "chirp": "animal_sound",
    "bark": "animal_sound",
    "meow": "animal_sound",
}

PANNS_REGEX_MAP: dict[str, tuple[str, ...]] = {
    "animal_sound": (
        r"\bbird\b", r"\bgoose\b", r"\bduck\b", r"\bdog\b", r"\bcat\b",
        r"\binsect\b", r"\bcrow\b", r"\brooster\b", r"\bfrog\b",
        r"\bwhale\b", r"\bcricket\b", r"\bchirp\b", r"\bbark\b", r"\bmeow\b",
        r"\banimal\b",
    ),
    "background_noise": (
        r"\bwhite noise\b", r"\bpink noise\b", r"\bbrown noise\b",
        r"\bstatic\b", r"\bsilence\b", r"\bhiss\b",
    ),
    "environmental_sound": (
        r"\brain\b", r"\bwind\b", r"\bwater\b", r"\bwave\b", r"\bthunder\b",
        r"\bfire\b", r"\bwind chime\b", r"\bfootstep\b", r"\brustle\b",
        r"\bstream\b", r"\bwaterfall\b",
    ),
    "human_speech": (
        r"\bspeech\b", r"\btalking\b", r"\bconversation\b", r"\bnarration\b",
        r"\bwhispering\b", r"\btelephone dialing\b", r"\bmale speech\b",
        r"\bfemale speech\b",
    ),
    "human_vocalization": (
        r"\blaughter\b", r"\bgiggl", r"\bbabbl", r"\bcrying\b", r"\bscream",
        r"\bsneeze\b", r"\bwheeze\b", r"\bgargling\b", r"\bthroat clearing\b",
        r"\bburping\b", r"\bsnoring\b", r"\bbreathing\b", r"\bsigh\b",
        r"\bgasp\b", r"\bshout\b", r"\byell\b", r"\bmoan\b",
    ),
    "impact_sound": (
        r"\bknock\b", r"\bbang\b", r"\bcrash\b", r"\bimpact\b", r"\bslam\b",
        r"\bthump\b", r"\btap\b", r"\bhit\b", r"\bbreaking\b", r"\bdrop\b",
        r"\bclatter\b", r"\bthud\b", r"\bhammer\b", r"\bcoin \(dropping\)\b",
        r"\bfinger snapping\b", r"\bgunshot\b", r"\bchop\b", r"\bplop\b",
    ),
    "mechanical_sound": (
        r"\bengine\b", r"\bmotor\b", r"\bmechanical\b", r"\bfan\b",
        r"\bpump\b", r"\bvehicle\b", r"\bcar\b", r"\btrain\b", r"\brail\b",
        r"\bcamera\b", r"\bscissors\b", r"\balarm\b", r"\bbell\b", r"\bhorn\b",
        r"\bclock\b", r"\bdoor\b", r"\bappliance\b", r"\bmachine\b",
        r"\btool\b", r"\bprinter\b", r"\bshaver\b", r"\brazor\b",
        r"\bmicrowave\b", r"\bpower tool\b", r"\bdrill\b", r"\bmechanisms\b",
        r"\bratchet\b", r"\bgears\b", r"\btelephone bell\b", r"\bringtone\b",
        r"\btick-tock\b",
    ),
    "music_sound": (
        r"\bmusic\b", r"\bmusical instrument\b", r"\bsinging\b", r"\bsong\b",
        r"\bguitar\b", r"\bpiano\b", r"\bdrum\b", r"\bpercussion\b",
        r"\bviolin\b", r"\bharp\b", r"\bsinging bowl\b", r"\bflute\b",
        r"\bsaxophone\b", r"\btrumpet\b", r"\btambourine\b", r"\bmaraca\b",
        r"\brattle \(instrument\)\b",
        r"\bscratching \(performance technique\)\b",
    ),
}

PANNS_MIN_ABSOLUTE_SCORE = 0.05
PANNS_MIN_RELATIVE_TO_TOP_TAG = 0.65



def progress_iterator(items: list[dict[str, Any]], description: str):
    """Return a tqdm iterator or a lightweight fallback iterator."""
    try:
        from tqdm import tqdm
        return tqdm(items, desc=description, unit="file")
    except ImportError:
        return items


def load_audio(path: Path, target_rate: int) -> np.ndarray:
    """Load finite mono float32 audio and resample it to the requested rate."""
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


def load_review_rows(csv_path: Path, audio_root: Path) -> list[dict[str, Any]]:
    """Load review metadata and safely resolve copied audio paths."""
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


def extract_feature_tensor(output: Any, torch: Any) -> Any:
    """Extract pooled embeddings across supported Transformers output versions."""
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


def run_clap(rows: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    """Score each recording against the authored CAEVRIS class prompts."""
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
    except ImportError as error:
        raise RuntimeError(
            "CLAP dependencies missing. Install with: uv add transformers"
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

    with torch.inference_mode():
        text_output = model.get_text_features(**text_inputs)
        text_features = extract_feature_tensor(text_output, torch)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

    results: list[dict[str, Any]] = []
    iterator = progress_iterator(rows, "CLAP audio audit")
    for index, row in enumerate(iterator, 1):
        audio = load_audio(Path(row["resolved_audio"]), TARGET_SAMPLE_RATE)
        audio_inputs = processor(
            audio=audio,
            sampling_rate=TARGET_SAMPLE_RATE,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            audio_output = model.get_audio_features(**audio_inputs)
            audio_features = extract_feature_tensor(audio_output, torch)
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
            "clap_top1_top2_margin": ranked[0][1] - ranked[1][1],
            "clap_class_scores": json.dumps(class_scores, ensure_ascii=False),
        })
        if not hasattr(iterator, "set_description") and index % 10 == 0:
            print(f"CLAP processed {index}/{len(rows)} files", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def map_single_panns_tag(tag: str) -> tuple[str | None, str]:
    """Map one AudioSet tag to one CAEVRIS class, preserving ambiguous tags."""
    normalized = re.sub(r"\s+", " ", tag.lower().strip())
    exact = PANNS_EXACT_MAP.get(normalized)
    if exact:
        return exact, "exact"

    matches = [
        class_name
        for class_name, patterns in PANNS_REGEX_MAP.items()
        if any(re.search(pattern, normalized) for pattern in patterns)
    ]
    if len(matches) == 1:
        return matches[0], "regex"
    if len(matches) > 1:
        return None, "ambiguous"
    return None, "unmapped"


def map_panns_tags(
    top_tags: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]], str | None, str]:
    """Map PANNs tags conservatively and reject weak lower-ranked substitutions."""
    mapped_tags: list[dict[str, Any]] = []
    mapped_candidates: list[tuple[str, float, str, str]] = []

    for item in top_tags:
        tag = str(item["tag"])
        score = float(item["score"])
        mapped_class, mapping_method = map_single_panns_tag(tag)
        mapped_tags.append({
            "tag": tag,
            "score": score,
            "mapped_class": mapped_class,
            "mapping_method": mapping_method,
        })
        if mapped_class:
            mapped_candidates.append((mapped_class, score, tag, mapping_method))

    if not top_tags:
        return {}, mapped_tags, None, "no_tags"

    dominant_tag = str(top_tags[0]["tag"])
    dominant_score = float(top_tags[0]["score"])
    dominant_class, _ = map_single_panns_tag(dominant_tag)

    if dominant_class:
        accepted = [
            candidate for candidate in mapped_candidates
            if candidate[0] == dominant_class
        ]
        mapping_status = "dominant_tag_mapped"
    else:
        if not mapped_candidates:
            return {}, mapped_tags, None, "no_mapped_tags"

        best_candidate = max(mapped_candidates, key=lambda item: item[1])
        best_class, best_score, _, _ = best_candidate
        relative_score = best_score / max(dominant_score, 1e-12)

        if (
            best_score < PANNS_MIN_ABSOLUTE_SCORE
            or relative_score < PANNS_MIN_RELATIVE_TO_TOP_TAG
        ):
            return {}, mapped_tags, None, "dominant_tag_unmapped_no_strong_match"

        accepted = [
            candidate for candidate in mapped_candidates
            if candidate[0] == best_class
            and candidate[1] >= PANNS_MIN_ABSOLUTE_SCORE
            and candidate[1] / max(dominant_score, 1e-12)
            >= PANNS_MIN_RELATIVE_TO_TOP_TAG
        ]
        mapping_status = "near_dominant_mapped_tag"

    class_scores: dict[str, float] = {}
    for class_name, score, _, _ in accepted:
        class_scores[class_name] = max(class_scores.get(class_name, 0.0), score)

    ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
    mapped_top1 = ranked[0][0] if ranked else None
    return class_scores, mapped_tags, mapped_top1, mapping_status


def run_panns(
    rows: list[dict[str, Any]],
    device: str,
    checkpoint_path: Path,
    min_duration_seconds: float,
) -> list[dict[str, Any]]:
    """Run PANNs and retain raw AudioSet tags plus conservative class mappings."""
    try:
        import torch
        from panns_inference import AudioTagging, labels
    except ImportError as error:
        raise RuntimeError(
            "PANNs dependency missing. Install with: uv add panns-inference"
        ) from error

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"PANNs checkpoint not found: {checkpoint_path}")

    model = AudioTagging(checkpoint_path=str(checkpoint_path), device=device)
    results: list[dict[str, Any]] = []
    iterator = progress_iterator(rows, "PANNs audio audit")

    for index, row in enumerate(iterator, 1):
        audio = load_audio(Path(row["resolved_audio"]), PANN_SAMPLE_RATE)
        original_duration = len(audio) / PANN_SAMPLE_RATE
        was_padded = len(audio) < int(min_duration_seconds * PANN_SAMPLE_RATE)
        if was_padded:
            minimum_samples = int(min_duration_seconds * PANN_SAMPLE_RATE)
            audio = np.pad(
                audio, (0, minimum_samples - len(audio)), mode="constant"
            )

        with torch.inference_mode():
            clipwise_output, _ = model.inference(audio[None, :])

        scores = np.asarray(clipwise_output).reshape(-1)
        top_indices = np.argsort(scores)[::-1][:10]
        top_tags = [
            {"tag": str(labels[int(i)]), "score": float(scores[int(i)])}
            for i in top_indices
        ]
        mapped_scores, mapped_tags, mapped_top1_class, mapping_status = map_panns_tags(top_tags)
        mapped_top1_score = mapped_scores.get(mapped_top1_class) if mapped_top1_class else None

        results.append({
            "review_id": row["review_id"],
            "record_id": row["record_id"],
            "panns_top_tags": json.dumps(top_tags, ensure_ascii=False),
            "panns_mapped_tags": json.dumps(mapped_tags, ensure_ascii=False),
            "panns_top1_tag": top_tags[0]["tag"],
            "panns_top1_score": top_tags[0]["score"],
            "panns_dominant_tag_mapped_class": map_single_panns_tag(top_tags[0]["tag"])[0],
            "panns_mapping_status": mapping_status,
            "panns_mapped_class_scores": json.dumps(
                mapped_scores, ensure_ascii=False
            ),
            "panns_mapped_top1": mapped_top1_class,
            "panns_mapped_top1_score": mapped_top1_score,
            "panns_original_duration_seconds": round(original_duration, 4),
            "panns_was_padded": was_padded,
        })
        if was_padded:
            print(
                f"[PANNs] Padded {row['review_id']} "
                f"from {original_duration:.3f}s to {min_duration_seconds:.3f}s",
                flush=True,
            )
        if not hasattr(iterator, "set_description") and index % 10 == 0:
            print(f"PANNs processed {index}/{len(rows)} files", flush=True)

    return results


def relation_to_reference(
    candidate: str | None,
    true_label: str,
    predicted_label: str,
) -> str:
    """Describe whether an independent class agrees with truth or CAEVRIS."""
    if not candidate:
        return "unmapped"
    if candidate == true_label:
        return "supports_true_label"
    if candidate == predicted_label:
        return "supports_caevris_prediction"
    return "supports_other_class"


def assign_audit_status(result: dict[str, Any]) -> str:
    """Combine CLAP and mapped PANNs relations without treating either as truth."""
    clap_relation = result["clap_relation"]
    panns_relation = result["panns_relation"]

    if clap_relation == "supports_true_label" and panns_relation == "supports_true_label":
        return "both_independent_models_support_true_label"
    if (
        clap_relation == "supports_caevris_prediction"
        and panns_relation == "supports_caevris_prediction"
    ):
        return "both_independent_models_support_caevris_prediction"
    if clap_relation == "supports_true_label" and panns_relation == "supports_caevris_prediction":
        return "clap_true_panns_caevris"
    if clap_relation == "supports_caevris_prediction" and panns_relation == "supports_true_label":
        return "clap_caevris_panns_true"
    if clap_relation == "supports_true_label" or panns_relation == "supports_true_label":
        return "single_model_supports_true_label"
    if (
        clap_relation == "supports_caevris_prediction"
        or panns_relation == "supports_caevris_prediction"
    ):
        return "single_model_supports_caevris_prediction"
    if clap_relation == "supports_other_class" or panns_relation == "supports_other_class":
        return "independent_model_suggests_other_class"
    return "insufficient_or_unmapped_independent_evidence"


def assign_review_priority(result: dict[str, Any]) -> tuple[str, str]:
    """Assign a transparent review priority from model relations and CLAP margin."""
    status = result["audit_status"]
    margin = result.get("clap_top1_top2_margin")
    margin = float(margin) if margin is not None else 0.0

    if status in {
        "clap_true_panns_caevris",
        "clap_caevris_panns_true",
        "independent_model_suggests_other_class",
    }:
        return "high", "Independent model disagreement or third-class suggestion."
    if status == "both_independent_models_support_caevris_prediction":
        return "high", "Both independent model mappings support the CAEVRIS prediction; verify the reference label."
    if status == "both_independent_models_support_true_label":
        return "low", "Both independent model mappings support the reference label."
    if status == "insufficient_or_unmapped_independent_evidence":
        return "medium", "Independent evidence is weak or cannot be mapped reliably."
    if margin < 0.015:
        return "medium", "CLAP top-two class scores are close."
    return "medium", "Only one independent model provides a direct class-level match."


def write_outputs(
    rows: list[dict[str, Any]],
    clap_results: list[dict[str, Any]],
    panns_results: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    """Merge results, assign explainable review statuses, and write CSV/JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clap_by_id = {row["review_id"]: row for row in clap_results}
    panns_by_id = {row["review_id"]: row for row in panns_results}

    merged: list[dict[str, Any]] = []
    for source_row in rows:
        result = dict(source_row)
        result.pop("resolved_audio", None)
        result.update(clap_by_id.get(source_row["review_id"], {}))
        result.update(panns_by_id.get(source_row["review_id"], {}))

        true_label = str(source_row.get("true_label", "")).strip()
        predicted_label = str(source_row.get("predicted_label", "")).strip()
        result["clap_relation"] = relation_to_reference(
            result.get("clap_top1"), true_label, predicted_label
        )
        result["panns_relation"] = relation_to_reference(
            result.get("panns_mapped_top1"), true_label, predicted_label
        )
        result["audit_status"] = assign_audit_status(result)
        result["review_priority"], result["priority_reason"] = assign_review_priority(result)
        merged.append(result)

    merged.sort(
        key=lambda row: (
            {"high": 0, "medium": 1, "low": 2}.get(row["review_priority"], 3),
            str(row.get("review_id", "")),
        )
    )

    csv_path = output_dir / "automated_audio_audit_v02_1.csv"
    fieldnames = list(dict.fromkeys(key for row in merged for key in row))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    status_counts = Counter(row["audit_status"] for row in merged)
    priority_counts = Counter(row["review_priority"] for row in merged)
    sample_type_counts: dict[str, dict[str, int]] = {}
    for sample_type in sorted({str(row.get("sample_type", "")) for row in merged}):
        subset = [row for row in merged if str(row.get("sample_type", "")) == sample_type]
        sample_type_counts[sample_type] = dict(Counter(
            row["audit_status"] for row in subset
        ))

    summary = {
        "samples": len(merged),
        "clap_enabled": bool(clap_results),
        "panns_enabled": bool(panns_results),
        "audit_status_counts": dict(sorted(status_counts.items())),
        "review_priority_counts": dict(sorted(priority_counts.items())),
        "sample_type_status_counts": sample_type_counts,
        "panns_mapping": {
            "mapped_samples": sum(bool(row.get("panns_mapped_top1")) for row in merged),
            "unmapped_samples": sum(not bool(row.get("panns_mapped_top1")) for row in merged),
            "mapping_status_counts": dict(Counter(
                str(row.get("panns_mapping_status", "not_run")) for row in merged
            )),
            "minimum_absolute_score": PANNS_MIN_ABSOLUTE_SCORE,
            "minimum_relative_to_dominant_tag": PANNS_MIN_RELATIVE_TO_TOP_TAG,
            "note": (
                "Exact aliases and conservative regex rules are used. If the dominant "
                "AudioSet tag is unmapped, a lower-ranked mapped tag is accepted only "
                "when it reaches both configured absolute and relative score thresholds. "
                "Unmatched/weak tags remain unmapped; mappings are review aids, not ground truth."
            ),
        },
        "caution": (
            "CLAP similarities are not calibrated probabilities. PANNs scores are "
            "AudioSet tag scores, not calibrated CAEVRIS class probabilities. "
            "All model outputs are supporting evidence only; no source labels are changed."
        ),
    }
    summary_path = output_dir / "automated_audio_audit_summary_v02_1.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "outputs": [str(csv_path), str(summary_path)],
        "summary": summary,
    }, indent=2, ensure_ascii=False))


def main() -> None:
    """Parse arguments and run selected independent audio models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--models", default="clap,panns",
        help="Comma-separated subset: clap,panns",
    )
    parser.add_argument(
        "--panns-checkpoint", type=Path, default=DEFAULT_PANNS_CHECKPOINT,
        help="Path to the converted PANNs CNN14 checkpoint.",
    )
    parser.add_argument(
        "--panns-min-duration", type=float, default=1.0,
        help="Zero-pad PANNs input shorter than this duration (seconds).",
    )
    args = parser.parse_args()

    if args.panns_min_duration <= 0:
        raise ValueError("--panns-min-duration must be greater than zero.")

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
    selected = {
        name.strip().lower() for name in args.models.split(",") if name.strip()
    }
    unknown = selected - {"clap", "panns"}
    if unknown or not selected:
        raise ValueError(f"Unsupported model selection: {sorted(unknown)}")

    clap_results = run_clap(rows, device) if "clap" in selected else []
    panns_results = (
        run_panns(rows, device, args.panns_checkpoint, args.panns_min_duration)
        if "panns" in selected else []
    )
    write_outputs(rows, clap_results, panns_results, args.output_dir)


if __name__ == "__main__":
    main()

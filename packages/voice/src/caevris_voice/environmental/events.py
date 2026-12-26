"""Offline acoustic event proposals and review-clip generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import wave

import numpy as np


@dataclass(frozen=True, slots=True)
class EventDetectionConfig:
    """Configure level- and spectrum-based event proposals."""

    frame_ms: float = 32.0
    hop_ms: float = 10.0
    absolute_threshold_dbfs: float = -72.0
    noise_margin_db: float = 12.0
    spectral_flux_percentile: float = 95.0
    spectral_flux_multiplier: float = 1.5
    spectral_shape_min_centroid_delta_hz: float = 500.0
    spectral_shape_max_flatness: float = 0.24
    minimum_event_seconds: float = 0.08
    merge_gap_seconds: float = 0.25
    pre_roll_seconds: float = 0.75
    post_roll_seconds: float = 0.75
    random_background_clips: int = 20
    background_clip_seconds: float = 2.0
    random_seed: int = 42

    def validate(self) -> None:
        """Validate frame geometry, thresholds and clip durations."""
        positive = (
            self.frame_ms, self.hop_ms, self.minimum_event_seconds,
            self.merge_gap_seconds, self.pre_roll_seconds,
            self.post_roll_seconds, self.background_clip_seconds,
            self.spectral_flux_multiplier,
            self.spectral_shape_min_centroid_delta_hz,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Frame, threshold and duration settings must be finite and positive.")
        if self.hop_ms > self.frame_ms:
            raise ValueError("hop_ms must not exceed frame_ms.")
        if self.absolute_threshold_dbfs > 0 or self.noise_margin_db < 0:
            raise ValueError("Invalid dBFS threshold or noise margin.")
        if not 50.0 <= self.spectral_flux_percentile <= 100.0:
            raise ValueError("spectral_flux_percentile must be between 50 and 100.")
        if not 0.0 < self.spectral_shape_max_flatness <= 1.0:
            raise ValueError("spectral_shape_max_flatness must be in (0, 1].")
        if self.random_background_clips < 0:
            raise ValueError("random_background_clips cannot be negative.")


@dataclass(frozen=True, slots=True)
class AudioEvent:
    """Represent a proposed event and its expanded review window."""

    event_id: str
    start_sample: int
    end_sample: int
    clip_start_sample: int
    clip_end_sample: int
    peak_dbfs: float
    median_dbfs: float
    proposal_reason: str = "energy_above_adaptive_threshold"
    label: str = "unreviewed"
    median_spectral_centroid_hz: float = 0.0
    median_spectral_flatness: float = 0.0
    peak_spectral_flux: float = 0.0


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    """Store frame-level acoustic measurements used by the detector."""

    rms_dbfs: float
    spectral_centroid_hz: float
    spectral_flatness: float
    spectral_flux: float


def read_pcm16_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed mono PCM16 WAV file into normalized float32."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16 WAV.")
        if wav_file.getcomptype() != "NONE":
            raise ValueError("Compressed WAV is not supported.")
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError("WAV file contains no samples.")
    return audio, sample_rate


def _dbfs(frame: np.ndarray) -> float:
    """Calculate RMS level in dBFS with a finite floor for silence."""
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, 1e-8))


def extract_frame_features(
    audio: np.ndarray,
    sample_rate: int,
    config: EventDetectionConfig | None = None,
) -> tuple[list[FrameFeatures], list[int]]:
    """Extract overlapping RMS and spectral features from mono audio."""
    settings = config or EventDetectionConfig()
    settings.validate()
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("audio must be a non-empty finite mono array.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")

    frame_size = max(2, round(sample_rate * settings.frame_ms / 1000.0))
    hop_size = max(1, round(sample_rate * settings.hop_ms / 1000.0))
    frequencies = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    window = np.hanning(frame_size).astype(np.float32)
    features: list[FrameFeatures] = []
    starts: list[int] = []
    previous_normalized: np.ndarray | None = None

    for start in range(0, samples.size - frame_size + 1, hop_size):
        frame = samples[start:start + frame_size]
        magnitude = np.abs(np.fft.rfft(frame * window)).astype(np.float64)
        total = float(np.sum(magnitude))
        centroid = float(np.sum(frequencies * magnitude) / total) if total > 1e-12 else 0.0
        flatness = float(
            np.exp(np.mean(np.log(magnitude + 1e-12)))
            / (np.mean(magnitude) + 1e-12)
        )
        normalized = magnitude / (total + 1e-12)
        flux = (
            0.0 if previous_normalized is None
            else float(np.sum(np.maximum(normalized - previous_normalized, 0.0)))
        )
        features.append(FrameFeatures(_dbfs(frame), centroid, flatness, flux))
        starts.append(start)
        previous_normalized = normalized

    return features, starts


def _merge_overlapping_events(events: list[AudioEvent]) -> list[AudioEvent]:
    """Merge proposals whose expanded review clips overlap.

    This avoids exporting multiple near-duplicate clips for detections that
    belong to one continuous acoustic region.
    """
    if not events:
        return []
    ordered = sorted(events, key=lambda event: event.clip_start_sample)
    merged: list[AudioEvent] = [ordered[0]]
    for event in ordered[1:]:
        previous = merged[-1]
        if event.clip_start_sample <= previous.clip_end_sample:
            reasons = sorted(set(previous.proposal_reason.split("+") + event.proposal_reason.split("+")))
            merged[-1] = AudioEvent(
                event_id=previous.event_id,
                start_sample=min(previous.start_sample, event.start_sample),
                end_sample=max(previous.end_sample, event.end_sample),
                clip_start_sample=min(previous.clip_start_sample, event.clip_start_sample),
                clip_end_sample=max(previous.clip_end_sample, event.clip_end_sample),
                peak_dbfs=max(previous.peak_dbfs, event.peak_dbfs),
                median_dbfs=float(np.mean([previous.median_dbfs, event.median_dbfs])),
                proposal_reason="+".join(reason for reason in reasons if reason),
                label="unreviewed",
                median_spectral_centroid_hz=float(np.mean([
                    previous.median_spectral_centroid_hz,
                    event.median_spectral_centroid_hz,
                ])),
                median_spectral_flatness=float(np.mean([
                    previous.median_spectral_flatness,
                    event.median_spectral_flatness,
                ])),
                peak_spectral_flux=max(previous.peak_spectral_flux, event.peak_spectral_flux),
            )
        else:
            merged.append(event)
    return [
        AudioEvent(
            event_id=f"event-{index:05d}",
            start_sample=event.start_sample,
            end_sample=event.end_sample,
            clip_start_sample=event.clip_start_sample,
            clip_end_sample=event.clip_end_sample,
            peak_dbfs=event.peak_dbfs,
            median_dbfs=event.median_dbfs,
            proposal_reason=event.proposal_reason,
            label=event.label,
            median_spectral_centroid_hz=event.median_spectral_centroid_hz,
            median_spectral_flatness=event.median_spectral_flatness,
            peak_spectral_flux=event.peak_spectral_flux,
        )
        for index, event in enumerate(merged, start=1)
    ]


def detect_audio_events(
    audio: np.ndarray,
    sample_rate: int,
    config: EventDetectionConfig | None = None,
) -> list[AudioEvent]:
    """Propose events using RMS, spectral novelty and sustained shape changes.

    The spectral-shape path compares frames with a low-level background baseline.
    It catches sustained tonal changes that a one-frame spectral-flux peak misses.
    This remains event proposal logic, not source classification.
    """
    settings = config or EventDetectionConfig()
    settings.validate()
    samples = np.asarray(audio, dtype=np.float32)
    features, starts = extract_frame_features(samples, sample_rate, settings)
    if not features:
        return []

    levels = np.asarray([item.rms_dbfs for item in features], dtype=np.float64)
    centroids = np.asarray([item.spectral_centroid_hz for item in features], dtype=np.float64)
    flatness = np.asarray([item.spectral_flatness for item in features], dtype=np.float64)
    fluxes = np.asarray([item.spectral_flux for item in features], dtype=np.float64)

    noise_floor = float(np.percentile(levels, 35))
    energy_threshold = max(settings.absolute_threshold_dbfs, noise_floor + settings.noise_margin_db)
    energy_candidate = levels >= energy_threshold

    # Estimate spectral background from quieter frames, not from the loudest events.
    quiet_limit = float(np.percentile(levels, 60))
    quiet_mask = levels <= quiet_limit
    baseline_centroid = float(np.median(centroids[quiet_mask]))
    baseline_flatness = float(np.median(flatness[quiet_mask]))

    flux_reference = float(np.percentile(fluxes, settings.spectral_flux_percentile))
    flux_threshold = max(0.02, flux_reference * settings.spectral_flux_multiplier)
    flux_candidate = fluxes >= flux_threshold
    shape_candidate = (
        (np.abs(centroids - baseline_centroid) >= settings.spectral_shape_min_centroid_delta_hz)
        & (flatness <= settings.spectral_shape_max_flatness)
        & (flatness < baseline_flatness * 0.8)
    )
    # Flux marks the onset inside a sustained shape-change proposal. A lone
    # one-frame flux spike is too sensitive to clicks and quantization noise.
    spectral_candidate = shape_candidate
    active = energy_candidate | spectral_candidate

    hop_size = max(1, round(sample_rate * settings.hop_ms / 1000.0))
    frame_size = max(2, round(sample_rate * settings.frame_ms / 1000.0))
    max_gap_frames = max(0, round(settings.merge_gap_seconds * sample_rate / hop_size))
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    gap_count = 0
    for index, is_active in enumerate(active):
        if is_active:
            if run_start is None:
                run_start = index
            gap_count = 0
        elif run_start is not None:
            gap_count += 1
            if gap_count > max_gap_frames:
                run_end = index - gap_count + 1
                runs.append((run_start, max(run_start + 1, run_end)))
                run_start = None
                gap_count = 0
    if run_start is not None:
        runs.append((run_start, len(active)))

    minimum_frames = max(1, int(np.ceil(settings.minimum_event_seconds * sample_rate / hop_size)))
    pre_samples = round(settings.pre_roll_seconds * sample_rate)
    post_samples = round(settings.post_roll_seconds * sample_rate)
    events: list[AudioEvent] = []
    for start_index, end_index in runs:
        if end_index - start_index < minimum_frames:
            continue
        start_sample = starts[start_index]
        end_sample = min(samples.size, starts[end_index - 1] + frame_size)
        local_levels = levels[start_index:end_index]
        reasons: list[str] = []
        if bool(np.any(energy_candidate[start_index:end_index])):
            reasons.append("energy_above_adaptive_threshold")
        if bool(np.any(shape_candidate[start_index:end_index])):
            reasons.append("spectral_change")
        events.append(AudioEvent(
            event_id=f"event-{len(events) + 1:05d}",
            start_sample=start_sample,
            end_sample=end_sample,
            clip_start_sample=max(0, start_sample - pre_samples),
            clip_end_sample=min(samples.size, end_sample + post_samples),
            peak_dbfs=float(np.max(local_levels)),
            median_dbfs=float(np.median(local_levels)),
            proposal_reason="+".join(reasons),
            median_spectral_centroid_hz=float(np.median(centroids[start_index:end_index])),
            median_spectral_flatness=float(np.median(flatness[start_index:end_index])),
            peak_spectral_flux=float(np.max(fluxes[start_index:end_index])),
        ))
    return _merge_overlapping_events(events)


def export_review_package(
    wav_path: str | Path,
    output_dir: str | Path,
    config: EventDetectionConfig | None = None,
) -> dict[str, int]:
    """Export proposed event clips and random background clips for review."""
    settings = config or EventDetectionConfig()
    audio, sample_rate = read_pcm16_mono(wav_path)
    events = detect_audio_events(audio, sample_rate, settings)
    source_path = Path(wav_path).resolve()
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    session_id = source_digest[:16]
    destination = Path(output_dir)
    event_dir = destination / "events"
    background_dir = destination / "background"
    event_dir.mkdir(parents=True, exist_ok=True)
    background_dir.mkdir(parents=True, exist_ok=True)

    def write_clip(path: Path, clip: np.ndarray) -> None:
        """Write one normalized float clip as mono PCM16 WAV."""
        pcm = np.round(np.clip(clip, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm.tobytes())

    manifest: list[dict] = []
    for event in events:
        clip = audio[event.clip_start_sample:event.clip_end_sample]
        clip_path = event_dir / f"{event.event_id}.wav"
        write_clip(clip_path, clip)
        record = asdict(event)
        record.update({
            "clip_path": str(clip_path.relative_to(destination)).replace("\\\\", "/"),
            "sample_rate": sample_rate,
            "review_required": True,
            "review_status": "unreviewed",
            "source_session_id": session_id,
            "source_start_seconds": event.start_sample / sample_rate,
            "source_end_seconds": event.end_sample / sample_rate,
        })
        manifest.append(record)

    rng = np.random.default_rng(settings.random_seed)
    clip_samples = round(settings.background_clip_seconds * sample_rate)
    occupied = [(event.clip_start_sample, event.clip_end_sample) for event in events]
    candidates: list[int] = []
    if audio.size >= clip_samples:
        max_start = audio.size - clip_samples
        attempts = max(100, settings.random_background_clips * 30)
        for _ in range(attempts):
            start = int(rng.integers(0, max_start + 1))
            end = start + clip_samples
            if not any(start < occupied_end and end > occupied_start for occupied_start, occupied_end in occupied):
                candidates.append(start)
            if len(candidates) >= settings.random_background_clips:
                break

    for index, start in enumerate(candidates, start=1):
        clip_path = background_dir / f"background-{index:05d}.wav"
        write_clip(clip_path, audio[start:start + clip_samples])
        manifest.append({
            "event_id": f"background-{index:05d}",
            "label": "unreviewed_background",
            "start_sample": start,
            "end_sample": start + clip_samples,
            "clip_start_sample": start,
            "clip_end_sample": start + clip_samples,
            "clip_path": str(clip_path.relative_to(destination)).replace("\\", "/"),
            "sample_rate": sample_rate,
            "review_required": True,
            "review_status": "unreviewed",
            "source_session_id": session_id,
            "source_start_seconds": start / sample_rate,
            "source_end_seconds": (start + clip_samples) / sample_rate,
            "proposal_reason": "random_background_sample",
        })

    manifest_path = destination / "review_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 3,
        "detector_version": "environmental-v0.3",
        "source_wav": str(source_path),
        "source_filename": source_path.name,
        "source_session_id": session_id,
        "source_sha256": source_digest,
        "source_sample_count": int(audio.size),
        "sample_rate": sample_rate,
        "source_duration_seconds": audio.size / sample_rate,
        "detector_settings": asdict(settings),
        "energy_noise_floor_dbfs": float(np.percentile(
            [item.rms_dbfs for item in extract_frame_features(audio, sample_rate, settings)[0]], 35
        )),
        "event_count": len(events),
        "background_count": len(candidates),
        "events": manifest,
        "labels": [
            "cat_meow", "cat_purring", "cat_movement", "human_speech",
            "human_whisper", "other_animal", "background_noise", "unknown",
        ],
        "note": "RMS and sustained spectral-shape proposals only; labels require manual review. Flux is recorded as a feature, not used alone to trigger events.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"events": len(events), "background": len(candidates), "manifest": 1}

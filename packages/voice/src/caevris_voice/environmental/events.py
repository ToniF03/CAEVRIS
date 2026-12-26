"""Offline event proposal and review-clip generation for captured WAV files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import wave

import numpy as np


@dataclass(frozen=True, slots=True)
class EventDetectionConfig:
    """Set conservative frame-level thresholds for event proposals."""

    frame_ms: float = 20.0
    hop_ms: float = 10.0
    absolute_threshold_dbfs: float = -72.0
    noise_margin_db: float = 12.0
    minimum_event_seconds: float = 0.08
    merge_gap_seconds: float = 0.25
    pre_roll_seconds: float = 0.75
    post_roll_seconds: float = 0.75
    random_background_clips: int = 20
    background_clip_seconds: float = 2.0
    random_seed: int = 42

    def validate(self) -> None:
        """Validate frame geometry, thresholds, and clip durations."""
        positive = (
            self.frame_ms, self.hop_ms, self.minimum_event_seconds,
            self.merge_gap_seconds, self.pre_roll_seconds,
            self.post_roll_seconds, self.background_clip_seconds,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Frame and duration settings must be finite and positive.")
        if self.hop_ms > self.frame_ms:
            raise ValueError("hop_ms must not exceed frame_ms.")
        if self.absolute_threshold_dbfs > 0 or self.noise_margin_db < 0:
            raise ValueError("Invalid dBFS threshold or noise margin.")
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


def detect_audio_events(
    audio: np.ndarray,
    sample_rate: int,
    config: EventDetectionConfig | None = None,
) -> list[AudioEvent]:
    """Propose acoustic events using RMS level and a robust noise estimate.

    The detector intentionally does not identify cats, speech, or any source.
    Every proposal requires human review.
    """
    settings = config or EventDetectionConfig()
    settings.validate()
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("audio must be a non-empty finite mono array.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    frame_size = max(1, round(sample_rate * settings.frame_ms / 1000.0))
    hop_size = max(1, round(sample_rate * settings.hop_ms / 1000.0))
    levels: list[float] = []
    starts: list[int] = []
    for start in range(0, max(1, samples.size - frame_size + 1), hop_size):
        frame = samples[start : start + frame_size]
        if frame.size < frame_size:
            break
        starts.append(start)
        levels.append(_dbfs(frame))

    if not levels:
        return []
    level_array = np.asarray(levels, dtype=np.float64)
    noise_floor = float(np.percentile(level_array, 35))
    threshold = max(settings.absolute_threshold_dbfs, noise_floor + settings.noise_margin_db)
    active = level_array >= threshold

    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    max_gap_frames = max(0, round(settings.merge_gap_seconds * sample_rate / hop_size))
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
        end_sample = min(samples.size, starts[min(end_index - 1, len(starts) - 1)] + frame_size)
        local_levels = level_array[start_index:end_index]
        events.append(AudioEvent(
            event_id=f"event-{len(events) + 1:05d}",
            start_sample=start_sample,
            end_sample=end_sample,
            clip_start_sample=max(0, start_sample - pre_samples),
            clip_end_sample=min(samples.size, end_sample + post_samples),
            peak_dbfs=float(np.max(local_levels)),
            median_dbfs=float(np.median(local_levels)),
        ))
    return events


def export_review_package(
    wav_path: str | Path,
    output_dir: str | Path,
    config: EventDetectionConfig | None = None,
) -> dict[str, int]:
    """Export proposed event clips and random background clips for review."""
    settings = config or EventDetectionConfig()
    audio, sample_rate = read_pcm16_mono(wav_path)
    events = detect_audio_events(audio, sample_rate, settings)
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
            "clip_path": str(clip_path.relative_to(destination)).replace("\\", "/"),
            "sample_rate": sample_rate,
            "review_required": True,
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
            "proposal_reason": "random_background_sample",
        })

    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "review_manifest.json"
    manifest_path.write_text(
        json.dumps({
            "schema_version": 1,
            "source_wav": str(Path(wav_path).resolve()),
            "sample_rate": sample_rate,
            "source_duration_seconds": audio.size / sample_rate,
            "event_count": len(events),
            "background_count": len(candidates),
            "events": manifest,
            "labels": [
                "cat_meow", "cat_purring", "cat_movement", "human_speech",
                "human_whisper", "other_animal", "background_noise", "unknown",
            ],
            "note": "All labels are provisional until manually reviewed.",
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"events": len(events), "background": len(candidates), "manifest": 1}

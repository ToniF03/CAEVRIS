"""Audio recording and persistence for the CAEVRIS WakeNet dataset."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from caevris_voice.wakenet.dataset.provenance import OriginType, SampleProvenance
from caevris_voice.wakenet.dataset.schema import (
    DatasetSplit,
    RecordingMetadata,
    SampleLabel,
    SourceType,
    SpeakerMetadata,
    WakeWordSample,
)


class WakeNetDatasetRecorder:
    """Record or persist individual WakeNet samples and their metadata."""

    def __init__(self, dataset_root: str | Path) -> None:
        """Initialize the recorder and create the dataset directory layout."""
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        (self.dataset_root / "raw" / "positive").mkdir(parents=True, exist_ok=True)
        (self.dataset_root / "raw" / "negative").mkdir(parents=True, exist_ok=True)
        (self.dataset_root / "metadata" / "samples").mkdir(parents=True, exist_ok=True)
        (self.dataset_root / "metadata" / "speakers").mkdir(parents=True, exist_ok=True)

    def capture_microphone(
        self,
        duration_seconds: float,
        *,
        device: int | str | None = None,
        sample_rate: int = 16_000,
    ) -> NDArray[np.float32]:
        """Capture mono audio from the selected microphone using sounddevice.

        The optional sounddevice dependency is imported only when microphone
        capture is requested, so offline dataset processing remains usable
        without an audio device.
        """
        if isinstance(duration_seconds, bool) or not math.isfinite(duration_seconds):
            raise ValueError("duration_seconds must be finite and positive")
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero")
        if sample_rate != 16_000:
            raise ValueError("WakeNet recording must use a 16,000 Hz sample rate")

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Microphone recording requires the optional 'sounddevice' dependency. "
                "Install it with: uv add --optional audio sounddevice"
            ) from exc

        frame_count = round(duration_seconds * sample_rate)
        recording = sd.rec(
            frame_count,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
        return np.asarray(recording[:, 0], dtype=np.float32)

    def save_sample(
        self,
        audio: ArrayLike,
        *,
        label: SampleLabel,
        recording: RecordingMetadata,
        speaker: SpeakerMetadata | None = None,
        split: DatasetSplit | None = None,
        sample_id: str | None = None,
        provenance: SampleProvenance | None = None,
    ) -> WakeWordSample:
        """Validate and persist one recording with source lineage metadata.

        When provenance is omitted, create it from the recording session and
        speaker. All recordings from one speaker share a leakage group so
        that later dataset splitting can keep that speaker in one partition.
        """
        signal = self._validate_audio(audio)
        if recording.sample_rate != 16_000 or recording.channels != 1:
            raise ValueError("Recording metadata must describe 16 kHz mono audio")
        if abs(recording.duration_seconds - signal.size / recording.sample_rate) > (
            1.0 / recording.sample_rate
        ):
            raise ValueError("Recording duration does not match the audio sample count")
        if recording.source_type is not SourceType.RECORDED:
            raise ValueError("Microphone recorder only accepts source_type=RECORDED")
        if not isinstance(label, SampleLabel):
            raise TypeError("label must be a SampleLabel value")
        if speaker is not None and not isinstance(speaker, SpeakerMetadata):
            raise TypeError("speaker must be SpeakerMetadata or None")
        if provenance is not None and not isinstance(provenance, SampleProvenance):
            raise TypeError("provenance must be SampleProvenance or None")
        if label is SampleLabel.WAKE_WORD and speaker is None:
            raise ValueError("Positive wake-word recordings require speaker consent metadata")

        identifier = sample_id or uuid.uuid4().hex
        if not identifier.strip() or any(char in identifier for char in ("/", "\\", "..")):
            raise ValueError("sample_id must be a non-empty path-safe identifier")

        speaker_id = speaker.speaker_id if speaker is not None else None
        self._validate_path_component(recording.session_id, "session_id")
        if speaker_id is not None:
            self._validate_path_component(speaker_id, "speaker_id")
        class_folder = "positive" if label is SampleLabel.WAKE_WORD else "negative"
        speaker_folder = speaker_id or "unknown_speaker"
        relative_path = Path("raw") / class_folder / speaker_folder / recording.session_id / f"{identifier}.wav"
        audio_path = self.dataset_root / relative_path
        audio_path.parent.mkdir(parents=True, exist_ok=True)

        pcm16 = self._float_to_pcm16(signal)
        self._write_wav_atomic(audio_path, pcm16, recording.sample_rate)
        checksum = hashlib.sha256(audio_path.read_bytes()).hexdigest()

        stored_recording = RecordingMetadata(
            session_id=recording.session_id,
            environment=recording.environment,
            microphone=recording.microphone,
            speaking_style=recording.speaking_style,
            duration_seconds=signal.size / recording.sample_rate,
            sample_rate=recording.sample_rate,
            channels=1,
            source_type=recording.source_type,
            distance_m=recording.distance_m,
            checksum_sha256=checksum,
        )
        if provenance is None:
            origin_type = (
                OriginType.ENVIRONMENTAL_RECORDING
                if speaker_id is None and label is SampleLabel.NOT_WAKE_WORD
                else OriginType.RECORDED
            )
            leakage_group_id = (
                f"speaker:{speaker_id}"
                if speaker_id is not None
                else f"session:{recording.session_id}"
            )
            provenance = SampleProvenance(
                origin_type=origin_type,
                source_id=f"{recording.session_id}:{identifier}",
                leakage_group_id=leakage_group_id,
            )

        sample = WakeWordSample(
            sample_id=identifier,
            relative_path=relative_path.as_posix(),
            label=label,
            recording=stored_recording,
            speaker_id=speaker_id,
            split=split,
            provenance=provenance,
        )

        self._write_json(
            self.dataset_root / "metadata" / "samples" / f"{identifier}.json",
            sample.to_dict(),
        )
        if speaker is not None:
            self._write_json(
                self.dataset_root / "metadata" / "speakers" / f"{speaker.speaker_id}.json",
                speaker.to_dict(),
            )
        return sample

    @staticmethod
    def _validate_path_component(value: str, field_name: str) -> None:
        """Reject identifiers that could escape or alter the dataset directory."""
        if value in {".", ".."} or any(char in value for char in ("/", "\\", ":")):
            raise ValueError(f"{field_name} must be a single safe path component")

    @staticmethod
    def _validate_audio(audio: ArrayLike) -> NDArray[np.float32]:
        """Return finite mono floating-point audio after checking its range."""
        signal = np.asarray(audio)
        if signal.ndim == 2 and signal.shape[1] == 1:
            signal = signal[:, 0]
        if signal.ndim != 1:
            raise ValueError("Audio must be a mono one-dimensional signal")
        if signal.size == 0:
            raise ValueError("Audio must not be empty")
        if not np.issubdtype(signal.dtype, np.number):
            raise TypeError("Audio must contain numeric samples")
        signal = signal.astype(np.float32, copy=False)
        if not np.isfinite(signal).all():
            raise ValueError("Audio contains NaN or infinite values")
        if np.max(np.abs(signal)) > 1.0:
            raise ValueError("Float audio samples must be within [-1.0, 1.0]")
        return signal

    @staticmethod
    def _float_to_pcm16(audio: NDArray[np.float32]) -> NDArray[np.int16]:
        """Convert normalized float audio to little-endian-compatible PCM16."""
        scaled = np.clip(audio, -1.0, 1.0)
        return np.rint(scaled * 32767.0).astype("<i2")

    @staticmethod
    def _write_wav_atomic(
        path: Path,
        pcm16: NDArray[np.int16],
        sample_rate: int,
    ) -> None:
        """Write a PCM16 WAV to a temporary file before replacing the target."""
        temporary_path = path.with_suffix(".wav.tmp")
        try:
            with wave.open(str(temporary_path), "wb") as wav_file:
                wav_file.setnchannels(1)  # pylint: disable=no-member
                wav_file.setsampwidth(2)  # pylint: disable=no-member
                wav_file.setframerate(sample_rate)  # pylint: disable=no-member
                wav_file.writeframes(pcm16.tobytes())  # pylint: disable=no-member
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        """Write indented UTF-8 JSON metadata atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

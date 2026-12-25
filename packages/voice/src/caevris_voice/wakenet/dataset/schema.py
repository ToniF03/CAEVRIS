"""Typed data models for the CAEVRIS WakeNet dataset.

The schema deliberately has no dependency on audio or machine-learning libraries.
It describes dataset records; audio validation belongs in the dataset validator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Any

from caevris_voice.wakenet.dataset.provenance import (
    OriginType,
    SampleProvenance,
)


class SampleLabel(str, Enum):
    """The binary classification labels used by WakeNet."""

    WAKE_WORD = "wake_word"
    NOT_WAKE_WORD = "not_wake_word"


class SourceType(str, Enum):
    """The broad origin category of an audio recording."""

    RECORDED = "recorded"
    PUBLIC_DOMAIN = "public_domain"
    LICENSED = "licensed"
    SYNTHETIC = "synthetic"


class DatasetSplit(str, Enum):
    """The dataset partition assigned to a sample."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class SpeakerMetadata:
    """Describe a speaker without requiring personally identifying details."""

    speaker_id: str
    consent_confirmed: bool
    consent_version: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        """Validate speaker identity and consent metadata."""
        if not isinstance(self.speaker_id, str) or not self.speaker_id.strip():
            raise ValueError("speaker_id must not be empty")
        if not isinstance(self.consent_confirmed, bool):
            raise TypeError("consent_confirmed must be a bool")
        if not self.consent_confirmed:
            raise ValueError("A speaker record requires confirmed consent")
        if self.consent_version is not None and not self.consent_version.strip():
            raise ValueError("consent_version must be non-empty when provided")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RecordingMetadata:
    """Describe the technical and acoustic conditions of one recording."""

    session_id: str
    environment: str
    microphone: str
    speaking_style: str
    duration_seconds: float
    sample_rate: int = 16_000
    channels: int = 1
    source_type: SourceType = SourceType.RECORDED
    distance_m: float | None = None
    checksum_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate recording metadata and the required audio format."""
        for field_name in (
            "session_id",
            "environment",
            "microphone",
            "speaking_style",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(self.duration_seconds)
        ):
            raise ValueError("duration_seconds must be a finite positive number")
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero")

        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise TypeError("sample_rate must be an integer")
        if self.sample_rate != 16_000:
            raise ValueError("WakeNet dataset audio must use a 16,000 Hz sample rate")

        if isinstance(self.channels, bool) or not isinstance(self.channels, int):
            raise TypeError("channels must be an integer")
        if self.channels != 1:
            raise ValueError("WakeNet dataset audio must be mono (channels=1)")

        if not isinstance(self.source_type, SourceType):
            raise TypeError("source_type must be a SourceType value")

        if self.distance_m is not None:
            if (
                isinstance(self.distance_m, bool)
                or not isinstance(self.distance_m, (int, float))
                or not math.isfinite(self.distance_m)
            ):
                raise ValueError("distance_m must be a finite positive number")
            if self.distance_m <= 0:
                raise ValueError("distance_m must be greater than zero")

        if self.checksum_sha256 is not None:
            if not isinstance(self.checksum_sha256, str) or not re.fullmatch(
                r"[0-9a-fA-F]{64}", self.checksum_sha256
            ):
                raise ValueError(
                    "checksum_sha256 must contain exactly 64 hexadecimal characters"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        result = asdict(self)
        result["source_type"] = self.source_type.value
        return result


@dataclass(frozen=True, slots=True)
class WakeWordSample:
    """Represent one labeled audio file and its complete source provenance."""

    sample_id: str
    relative_path: str
    label: SampleLabel
    recording: RecordingMetadata
    speaker_id: str | None = None
    split: DatasetSplit | None = None
    provenance: SampleProvenance | None = None

    def __post_init__(self) -> None:
        """Validate sample identity, path, labels, split, and provenance."""
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")

        if not isinstance(self.relative_path, str) or not self.relative_path.strip():
            raise ValueError("relative_path must not be empty")

        posix_path = PurePosixPath(self.relative_path)
        windows_path = PureWindowsPath(self.relative_path)
        if (
            posix_path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or ".." in posix_path.parts
            or ".." in windows_path.parts
        ):
            raise ValueError(
                "relative_path must be a safe path relative to the dataset root"
            )

        if not isinstance(self.label, SampleLabel):
            raise TypeError("label must be a SampleLabel value")
        if not isinstance(self.recording, RecordingMetadata):
            raise TypeError("recording must be a RecordingMetadata instance")
        if self.speaker_id is not None:
            if not isinstance(self.speaker_id, str) or not self.speaker_id.strip():
                raise ValueError("speaker_id must be non-empty when provided")
        if self.split is not None and not isinstance(self.split, DatasetSplit):
            raise TypeError("split must be a DatasetSplit value or None")
        if self.provenance is not None and not isinstance(
            self.provenance, SampleProvenance
        ):
            raise TypeError("provenance must be a SampleProvenance value or None")

        if (
            self.label is SampleLabel.WAKE_WORD
            and self.recording.source_type is SourceType.RECORDED
            and self.speaker_id is None
        ):
            raise ValueError("Recorded wake-word samples require a speaker_id")

        if self.provenance is not None:
            self._validate_provenance_source_type()

    def _validate_provenance_source_type(self) -> None:
        """Ensure detailed provenance agrees with the broad recording source."""
        assert self.provenance is not None

        allowed_origins = {
            SourceType.RECORDED: {
                OriginType.RECORDED,
                OriginType.ENVIRONMENTAL_RECORDING,
            },
            SourceType.SYNTHETIC: {
                OriginType.TTS,
                OriginType.AUGMENTED,
            },
            SourceType.PUBLIC_DOMAIN: {OriginType.PUBLIC_DATASET},
            SourceType.LICENSED: {OriginType.PUBLIC_DATASET},
        }

        if self.provenance.origin_type not in allowed_origins[self.recording.source_type]:
            raise ValueError(
                "provenance origin_type is incompatible with recording.source_type"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a nested JSON-compatible dictionary representation."""
        return {
            "sample_id": self.sample_id,
            "relative_path": self.relative_path,
            "label": self.label.value,
            "speaker_id": self.speaker_id,
            "split": self.split.value if self.split is not None else None,
            "recording": self.recording.to_dict(),
            "provenance": (
                self.provenance.to_dict() if self.provenance is not None else None
            ),
        }

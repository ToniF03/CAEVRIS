"""Track the origin and lineage of WakeNet dataset samples."""

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class OriginType(str, Enum):
    """Describe how an audio sample entered the dataset."""

    RECORDED = "recorded"
    TTS = "tts"
    PUBLIC_DATASET = "public_dataset"
    ENVIRONMENTAL_RECORDING = "environmental_recording"
    AUGMENTED = "augmented"


@dataclass(frozen=True, slots=True)
class SampleProvenance:
    """Describe a sample's source, generation process, and leakage group.

    The leakage group identifies samples that must remain in the same
    dataset split. For example, all variants derived from one original
    recording should share a group identifier. TTS samples can be grouped
    by voice when evaluating generalization to unseen voices.
    """

    origin_type: OriginType
    source_id: str
    leakage_group_id: str
    provider: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    voice_id: str | None = None
    parent_sample_id: str | None = None
    augmentation_steps: tuple[str, ...] = ()
    license_name: str | None = None
    attribution: str | None = None

    def __post_init__(self) -> None:
        """Validate provenance fields according to the declared origin."""
        if not isinstance(self.origin_type, OriginType):
            raise TypeError("origin_type must be an OriginType value.")

        for field_name in ("source_id", "leakage_group_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        optional_strings = (
            "provider",
            "model_name",
            "model_version",
            "voice_id",
            "parent_sample_id",
            "license_name",
            "attribution",
        )
        for field_name in optional_strings:
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{field_name} must be None or non-empty.")

        if not isinstance(self.augmentation_steps, tuple):
            raise TypeError("augmentation_steps must be a tuple of strings.")
        if any(
            not isinstance(step, str) or not step.strip()
            for step in self.augmentation_steps
        ):
            raise ValueError("Every augmentation step must be non-empty.")

        if self.origin_type is OriginType.TTS:
            required = ("provider", "model_name", "voice_id")
            missing = [
                name for name in required if not getattr(self, name)
            ]
            if missing:
                raise ValueError(
                    "TTS provenance requires: " + ", ".join(missing)
                )

        elif self.origin_type is OriginType.AUGMENTED:
            if not self.parent_sample_id:
                raise ValueError(
                    "Augmented samples require parent_sample_id."
                )
            if not self.augmentation_steps:
                raise ValueError(
                    "Augmented samples require at least one augmentation step."
                )

        elif self.origin_type is OriginType.PUBLIC_DATASET:
            if not self.provider:
                raise ValueError(
                    "Public dataset samples require a provider or dataset name."
                )
            if not self.license_name:
                raise ValueError(
                    "Public dataset samples require license_name."
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the provenance."""
        result = asdict(self)
        result["origin_type"] = self.origin_type.value
        result["augmentation_steps"] = list(self.augmentation_steps)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SampleProvenance":
        """Build provenance metadata from a decoded JSON object."""
        values = dict(data)
        values["origin_type"] = OriginType(values["origin_type"])
        values["augmentation_steps"] = tuple(
            values.get("augmentation_steps", ())
        )
        return cls(**values)

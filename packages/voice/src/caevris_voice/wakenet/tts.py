"""Provider-independent text-to-speech interfaces for WakeNet dataset generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class TTSVoice:
    """Describe a voice exposed by a text-to-speech provider."""

    voice_id: str
    language: str
    description: str | None = None

    def __post_init__(self) -> None:
        """Validate the stable identifiers used to select a voice."""
        if not self.voice_id.strip():
            raise ValueError("voice_id must not be empty")
        if not self.language.strip():
            raise ValueError("language must not be empty")


@dataclass(frozen=True, slots=True)
class TTSRequest:
    """Define one synthesis request and its required output format."""

    text: str
    language: str
    voice_id: str
    sample_rate: int = 16_000

    def __post_init__(self) -> None:
        """Reject incomplete requests and unsupported sample-rate values."""
        if not self.text.strip():
            raise ValueError("text must not be empty")
        if not self.language.strip():
            raise ValueError("language must not be empty")
        if not self.voice_id.strip():
            raise ValueError("voice_id must not be empty")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise TypeError("sample_rate must be an integer")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")


@dataclass(frozen=True, slots=True)
class TTSOutput:
    """Hold raw audio returned by a provider before service validation."""

    audio: NDArray[np.generic]
    sample_rate: int
    synthesis_text: str | None = None


@dataclass(frozen=True, slots=True)
class TTSResult:
    """Hold validated audio and complete synthesis metadata."""

    audio: NDArray[np.float32]
    sample_rate: int
    provider_name: str
    model_name: str
    model_version: str
    voice_id: str
    language: str
    text: str
    synthesis_text: str


@runtime_checkable
class TTSProvider(Protocol):
    """Specify the minimal interface every CAEVRIS TTS adapter must implement."""

    @property
    def provider_name(self) -> str:
        """Return a stable provider identifier for dataset provenance."""
        ...

    @property
    def model_name(self) -> str:
        """Return the model identifier used for synthesis."""
        ...

    @property
    def model_version(self) -> str:
        """Return the provider's model version or an explicit version label."""
        ...

    def list_voices(self, language: str | None = None) -> Sequence[TTSVoice]:
        """List available voices, optionally filtered by language."""
        ...

    def synthesize(self, request: TTSRequest) -> TTSOutput:
        """Generate mono audio at the sample rate requested by the caller."""
        ...


class TTSValidationError(ValueError):
    """Raise when a provider returns audio that violates the TTS contract."""


class TTSService:
    """Validate provider output and attach consistent synthesis metadata."""

    def synthesize(self, provider: TTSProvider, request: TTSRequest) -> TTSResult:
        """Run synthesis and return validated float32 mono audio.

        Providers must return audio at the exact requested sample rate. Resampling
        is deliberately kept outside this interface so it can be implemented once
        and tested independently rather than varying by provider.
        """
        self._validate_provider_metadata(provider)

        output = provider.synthesize(request)
        if not isinstance(output, TTSOutput):
            raise TTSValidationError("provider must return a TTSOutput instance")
        if isinstance(output.sample_rate, bool) or not isinstance(output.sample_rate, int):
            raise TTSValidationError("provider sample_rate must be an integer")
        if output.sample_rate != request.sample_rate:
            raise TTSValidationError(
                f"provider returned {output.sample_rate} Hz; "
                f"{request.sample_rate} Hz was requested"
            )

        audio = np.asarray(output.audio)
        if audio.ndim != 1:
            raise TTSValidationError("provider audio must be mono and one-dimensional")
        if audio.size == 0:
            raise TTSValidationError("provider audio must not be empty")
        if not np.issubdtype(audio.dtype, np.number):
            raise TTSValidationError("provider audio must contain numeric samples")
        if not np.isfinite(audio).all():
            raise TTSValidationError("provider audio must contain only finite samples")

        audio_float32 = np.asarray(audio, dtype=np.float32)
        if not np.isfinite(audio_float32).all():
            raise TTSValidationError("audio cannot be represented safely as float32")
        if np.any(audio_float32 < -1.0) or np.any(audio_float32 > 1.0):
            raise TTSValidationError("provider audio samples must be within [-1.0, 1.0]")

        validated_audio = np.array(audio_float32, dtype=np.float32, copy=True)
        validated_audio.setflags(write=False)

        synthesis_text = output.synthesis_text or request.text
        if not isinstance(synthesis_text, str) or not synthesis_text.strip():
            raise TTSValidationError("synthesis_text must be a non-empty string")

        return TTSResult(
            audio=validated_audio,
            sample_rate=output.sample_rate,
            provider_name=provider.provider_name,
            model_name=provider.model_name,
            model_version=provider.model_version,
            voice_id=request.voice_id,
            language=request.language,
            text=request.text,
            synthesis_text=synthesis_text,
        )

    @staticmethod
    def _validate_provider_metadata(provider: TTSProvider) -> None:
        """Ensure provider identifiers are present before synthesis starts."""
        for attribute in ("provider_name", "model_name", "model_version"):
            value = getattr(provider, attribute, None)
            if not isinstance(value, str) or not value.strip():
                raise TTSValidationError(
                    f"provider must expose a non-empty {attribute}"
                )
        if not callable(getattr(provider, "synthesize", None)):
            raise TTSValidationError("provider must implement synthesize()")
        if not callable(getattr(provider, "list_voices", None)):
            raise TTSValidationError("provider must implement list_voices()")

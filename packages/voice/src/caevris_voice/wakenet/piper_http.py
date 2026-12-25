"""Piper HTTP adapter for the provider-independent CAEVRIS TTS interface."""

from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
import wave
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from caevris_voice.audio.resampling import resample_audio

from .tts import TTSOutput, TTSRequest, TTSVoice


class PiperProviderError(RuntimeError):
    """Raise when the configured Piper HTTP service cannot fulfill a request."""


class PiperTTSProvider:
    """Adapt a running Piper HTTP server to the CAEVRIS TTSProvider contract.

    ``sample_rate`` describes Piper's native WAV rate. ``output_sample_rate``
    describes the rate returned to CAEVRIS and requested through TTSRequest.
    Keeping both explicit prevents sample-rate metadata from being changed
    without actually converting the waveform.
    """

    def __init__(
        self,
        *,
        base_url: str,
        voice_id: str,
        language: str,
        sample_rate: int,
        output_sample_rate: int | None = None,
        model_version: str = "unversioned",
        length_scale: float = 1.0,
        pronunciation_overrides: Mapping[str, str] | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        """Configure Piper's native rate and CAEVRIS's desired output rate."""
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if not voice_id.strip() or not language.strip():
            raise ValueError("voice_id and language must not be empty")
        self._validate_sample_rate("sample_rate", sample_rate)
        if output_sample_rate is None:
            output_sample_rate = sample_rate
        self._validate_sample_rate("output_sample_rate", output_sample_rate)
        if not 0.5 <= length_scale <= 2.0:
            raise ValueError("length_scale must be between 0.5 and 2.0")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not model_version.strip():
            raise ValueError("model_version must not be empty")

        self._base_url = base_url.rstrip("/")
        self._voice_id = voice_id
        self._language = language
        self._sample_rate = sample_rate
        self._output_sample_rate = output_sample_rate
        self._model_version = model_version
        self._length_scale = float(length_scale)
        self._timeout_seconds = float(timeout_seconds)
        self._pronunciation_overrides = dict(pronunciation_overrides or {})

        for source, replacement in self._pronunciation_overrides.items():
            if not source.strip() or not replacement.strip():
                raise ValueError("pronunciation overrides must contain non-empty text")

    @staticmethod
    def _validate_sample_rate(name: str, value: int) -> None:
        """Reject booleans and non-positive/non-integer sample-rate values."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    @property
    def provider_name(self) -> str:
        """Return the stable provider identifier used in dataset provenance."""
        return "piper-http"

    @property
    def model_name(self) -> str:
        """Return the configured Piper voice/model identifier."""
        return self._voice_id

    @property
    def model_version(self) -> str:
        """Return the caller-supplied model revision label."""
        return self._model_version

    def list_voices(self, language: str | None = None) -> list[TTSVoice]:
        """Expose the single voice configured on this Piper server adapter."""
        if language is not None and language.casefold() != self._language.casefold():
            return []
        return [
            TTSVoice(
                voice_id=self._voice_id,
                language=self._language,
                description="Voice served by the configured Piper HTTP endpoint.",
            )
        ]

    def synthesize(self, request: TTSRequest) -> TTSOutput:
        """Synthesize with Piper, then convert the decoded waveform if needed."""
        if request.voice_id != self._voice_id:
            raise PiperProviderError(
                f"request voice {request.voice_id!r} does not match configured "
                f"voice {self._voice_id!r}"
            )
        if request.language.casefold() != self._language.casefold():
            raise PiperProviderError(
                f"request language {request.language!r} does not match "
                f"configured language {self._language!r}"
            )
        if request.sample_rate != self._output_sample_rate:
            raise PiperProviderError(
                f"adapter outputs {self._output_sample_rate} Hz; "
                f"request asked for {request.sample_rate} Hz"
            )

        synthesis_text = self._apply_pronunciation_overrides(request.text)
        payload = {
            "text": synthesis_text,
            "voice": self._voice_id,
            "length_scale": self._length_scale,
            "sentence_silence": 0.0,
        }
        request_object = urllib.request.Request(
            url=f"{self._base_url}/synthesize",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request_object, timeout=self._timeout_seconds
            ) as response:
                wav_bytes = response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise PiperProviderError(
                f"Could not reach Piper HTTP service at {self._base_url}: {exc}"
            ) from exc

        audio, native_sample_rate = self._decode_wav(wav_bytes)
        if native_sample_rate != self._sample_rate:
            raise PiperProviderError(
                f"Piper returned {native_sample_rate} Hz, but the configured "
                f"native rate is {self._sample_rate} Hz"
            )

        if native_sample_rate != self._output_sample_rate:
            audio = resample_audio(
                audio,
                original_sample_rate=native_sample_rate,
                target_sample_rate=self._output_sample_rate,
            )

        return TTSOutput(
            audio=audio,
            sample_rate=self._output_sample_rate,
            synthesis_text=synthesis_text,
        )

    def check_health(self) -> bool:
        """Return whether the configured Piper HTTP server reports healthy."""
        request_object = urllib.request.Request(
            f"{self._base_url}/health",
            method="GET",
        )
        try:
            with urllib.request.urlopen(
                request_object, timeout=self._timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise PiperProviderError(f"Piper health check failed: {exc}") from exc
        return body.get("status") == "healthy"

    def _apply_pronunciation_overrides(self, text: str) -> str:
        """Replace configured whole-word spellings with TTS-friendly readings."""
        transformed = text
        for source, replacement in self._pronunciation_overrides.items():
            pattern = re.compile(
                rf"(?<!\w){re.escape(source)}(?!\w)",
                re.IGNORECASE,
            )
            transformed = pattern.sub(lambda _: replacement, transformed)
        return transformed

    @staticmethod
    def _decode_wav(wav_bytes: bytes) -> tuple[NDArray[np.float32], int]:
        """Decode a mono PCM16 WAV response into normalized float32 samples."""
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                sample_rate = wav_file.getframerate()
                frame_count = wav_file.getnframes()
                compression = wav_file.getcomptype()
                frames = wav_file.readframes(frame_count)
        except (wave.Error, EOFError) as exc:
            raise PiperProviderError(
                f"Piper returned an invalid WAV response: {exc}"
            ) from exc

        if channels != 1:
            raise PiperProviderError(
                f"Piper returned {channels} channels; mono is required"
            )
        if sample_width != 2 or compression != "NONE":
            raise PiperProviderError(
                "Piper must return uncompressed 16-bit PCM WAV"
            )
        if sample_rate <= 0 or frame_count <= 0:
            raise PiperProviderError(
                "Piper returned an empty or invalid WAV stream"
            )

        pcm = np.frombuffer(frames, dtype="<i2")
        if pcm.size != frame_count:
            raise PiperProviderError(
                "Piper WAV frame count does not match its payload"
            )
        audio = pcm.astype(np.float32) / 32768.0
        return audio, sample_rate

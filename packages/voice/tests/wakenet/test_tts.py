"""Tests for the provider-independent WakeNet TTS interface."""

import numpy as np
import pytest

from caevris_voice.wakenet.tts import (
    TTSOutput,
    TTSRequest,
    TTSService,
    TTSValidationError,
    TTSVoice,
)


class FakeTTSProvider:
    """Provide deterministic audio for service and validation tests."""

    provider_name = "test-provider"
    model_name = "test-model"
    model_version = "1.0"

    def __init__(self, output: TTSOutput | None = None) -> None:
        """Store the output that the fake provider should return."""
        self.output = output or TTSOutput(
            audio=np.array([0.0, 0.25, -0.25], dtype=np.float32),
            sample_rate=16_000,
        )
        self.last_request: TTSRequest | None = None

    def list_voices(self, language: str | None = None) -> list[TTSVoice]:
        """Return a small deterministic voice catalogue."""
        voices = [
            TTSVoice("de-test", "de-DE", "German test voice"),
            TTSVoice("en-test", "en-US", "English test voice"),
        ]
        if language is None:
            return voices
        return [voice for voice in voices if voice.language == language]

    def synthesize(self, request: TTSRequest) -> TTSOutput:
        """Record the request and return the configured output."""
        self.last_request = request
        return self.output


def test_service_returns_validated_result_with_metadata() -> None:
    """Preserve request and provider metadata in the validated result."""
    provider = FakeTTSProvider()
    request = TTSRequest("CAEVRIS", "de-DE", "de-test")

    result = TTSService().synthesize(provider, request)

    assert result.sample_rate == 16_000
    assert result.provider_name == "test-provider"
    assert result.model_name == "test-model"
    assert result.model_version == "1.0"
    assert result.voice_id == "de-test"
    assert result.language == "de-DE"
    assert result.text == "CAEVRIS"
    assert result.audio.dtype == np.float32
    assert result.audio.ndim == 1
    assert not result.audio.flags.writeable


def test_service_passes_request_to_provider() -> None:
    """Pass the original synthesis request to the selected provider."""
    provider = FakeTTSProvider()
    request = TTSRequest("Hey CAEVRIS", "en-US", "en-test")

    TTSService().synthesize(provider, request)

    assert provider.last_request == request


def test_request_rejects_empty_text() -> None:
    """Reject synthesis requests without text."""
    with pytest.raises(ValueError, match="text"):
        TTSRequest(" ", "de-DE", "de-test")


@pytest.mark.parametrize("sample_rate", [0, -1])
def test_request_rejects_non_positive_sample_rate(sample_rate: int) -> None:
    """Reject zero and negative output sample rates."""
    with pytest.raises(ValueError, match="positive"):
        TTSRequest("CAEVRIS", "de-DE", "de-test", sample_rate)


def test_request_rejects_boolean_sample_rate() -> None:
    """Do not accept bool even though bool is an int subclass."""
    with pytest.raises(TypeError, match="integer"):
        TTSRequest("CAEVRIS", "de-DE", "de-test", True)


def test_service_rejects_wrong_sample_rate() -> None:
    """Require providers to honor the requested sample rate."""
    provider = FakeTTSProvider(
        TTSOutput(np.zeros(100, dtype=np.float32), 22_050)
    )

    with pytest.raises(TTSValidationError, match="22050 Hz"):
        TTSService().synthesize(provider, TTSRequest("CAEVRIS", "de-DE", "de-test"))


@pytest.mark.parametrize(
    "audio, message",
    [
        (np.zeros((10, 1), dtype=np.float32), "mono"),
        (np.array([], dtype=np.float32), "empty"),
        (np.array([0.0, np.nan], dtype=np.float32), "finite"),
        (np.array([0.0, np.inf], dtype=np.float32), "finite"),
        (np.array([0.0, 1.1], dtype=np.float32), "within"),
        (np.array([0.0, -1.1], dtype=np.float32), "within"),
    ],
)
def test_service_rejects_invalid_audio(audio: np.ndarray, message: str) -> None:
    """Reject malformed, non-finite, or out-of-range provider audio."""
    provider = FakeTTSProvider(TTSOutput(audio, 16_000))

    with pytest.raises(TTSValidationError, match=message):
        TTSService().synthesize(provider, TTSRequest("CAEVRIS", "de-DE", "de-test"))


def test_service_rejects_provider_without_metadata() -> None:
    """Require stable provider and model identifiers for provenance."""

    class IncompleteProvider(FakeTTSProvider):
        provider_name = ""

    with pytest.raises(TTSValidationError, match="provider_name"):
        TTSService().synthesize(
            IncompleteProvider(),
            TTSRequest("CAEVRIS", "de-DE", "de-test"),
        )


def test_list_voices_can_be_filtered_by_language() -> None:
    """Keep language filtering in the provider adapter contract."""
    provider = FakeTTSProvider()

    voices = provider.list_voices("de-DE")

    assert [voice.voice_id for voice in voices] == ["de-test"]


def test_result_audio_does_not_share_provider_memory() -> None:
    """Copy provider memory so later mutations cannot alter a TTS result."""
    source = np.array([0.1, 0.2], dtype=np.float32)
    provider = FakeTTSProvider(TTSOutput(source, 16_000))

    result = TTSService().synthesize(
        provider,
        TTSRequest("CAEVRIS", "de-DE", "de-test"),
    )
    source[0] = 0.9

    assert result.audio[0] == pytest.approx(0.1)

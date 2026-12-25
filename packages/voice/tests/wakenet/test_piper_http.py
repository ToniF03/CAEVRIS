"""Tests for the Piper HTTP adapter using a local fake HTTP server."""

from __future__ import annotations

import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from caevris_voice.wakenet.piper_http import PiperProviderError, PiperTTSProvider
from caevris_voice.wakenet.tts import TTSRequest, TTSService


def make_wav(sample_rate: int = 22_050) -> bytes:
    """Create a short mono PCM16 WAV response for adapter tests."""
    buffer = io.BytesIO()
    samples = np.array([0, 8192, -8192, 16384], dtype="<i2")
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


class FakePiperHandler(BaseHTTPRequestHandler):
    """Serve deterministic Piper-like health and synthesis endpoints."""

    requests: list[dict[str, object]] = []
    wav_response = make_wav()

    def do_GET(self) -> None:
        """Respond to the Piper health endpoint."""
        if self.path != "/health":
            self.send_error(404)
            return
        body = json.dumps({"status": "healthy"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        """Capture synthesis parameters and return a deterministic WAV file."""
        if self.path != "/synthesize":
            self.send_error(404)
            return
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.requests.append(payload)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(self.wav_response)))
        self.end_headers()
        self.wfile.write(self.wav_response)

    def log_message(self, format: str, *args: object) -> None:
        """Suppress HTTP server logs during tests."""
        return


@pytest.fixture
def piper_server():
    """Start and stop a local fake Piper HTTP server for one test."""
    FakePiperHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakePiperHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def make_provider(base_url: str, **kwargs: object) -> PiperTTSProvider:
    """Build the test adapter with the selected local HTTP endpoint."""
    options = {
        "base_url": base_url,
        "voice_id": "de_DE-thorsten-medium",
        "language": "de-DE",
        "sample_rate": 22_050,
        "output_sample_rate": 16_000,
        "model_version": "test-model-revision",
        "pronunciation_overrides": {"CAEVRIS": "Sävris"},
    }
    options.update(kwargs)
    return PiperTTSProvider(**options)


def test_lists_configured_voice(piper_server: str) -> None:
    """Expose the configured model as one selectable TTS voice."""
    provider = make_provider(piper_server)

    voices = provider.list_voices()

    assert len(voices) == 1
    assert voices[0].voice_id == "de_DE-thorsten-medium"
    assert provider.list_voices("en-US") == []


def test_health_check_uses_piper_health_endpoint(piper_server: str) -> None:
    """Report the healthy status returned by the Piper server."""
    assert make_provider(piper_server).check_health() is True


def test_synthesizes_and_rewrites_wake_word(piper_server: str) -> None:
    """Send Sävris to Piper while preserving CAEVRIS as the requested text."""
    provider = make_provider(piper_server)
    request = TTSRequest(
        text="Hey CAEVRIS!",
        language="de-DE",
        voice_id="de_DE-thorsten-medium",
        sample_rate=16_000,
    )

    result = TTSService().synthesize(provider, request)

    assert result.text == "Hey CAEVRIS!"
    assert result.synthesis_text == "Hey Sävris!"
    assert result.sample_rate == 16_000
    assert result.audio.size == round(4 * 16_000 / 22_050)
    assert result.provider_name == "piper-http"
    assert result.model_name == "de_DE-thorsten-medium"
    assert result.model_version == "test-model-revision"
    assert result.audio.dtype == np.float32
    assert np.all(np.isfinite(result.audio))
    assert np.all(np.abs(result.audio) <= 1.0)
    assert FakePiperHandler.requests[-1]["text"] == "Hey Sävris!"
    assert FakePiperHandler.requests[-1]["length_scale"] == 1.0


def test_override_is_whole_word_and_case_insensitive(piper_server: str) -> None:
    """Replace standalone case variants without changing embedded substrings."""
    provider = make_provider(piper_server)

    transformed = provider._apply_pronunciation_overrides(
        "CAEVRIS caevris XCAEVRIS CAEVRIS2"
    )

    assert transformed == "Sävris Sävris XCAEVRIS CAEVRIS2"


def test_rejects_wrong_voice(piper_server: str) -> None:
    """Reject a request for a voice not served by this adapter."""
    provider = make_provider(piper_server)
    request = TTSRequest("Hallo", "de-DE", "another-voice", 22_050)

    with pytest.raises(PiperProviderError, match="does not match"):
        provider.synthesize(request)


def test_rejects_wrong_language(piper_server: str) -> None:
    """Reject language mismatches rather than silently using the German voice."""
    provider = make_provider(piper_server)
    request = TTSRequest("Hello", "en-US", "de_DE-thorsten-medium", 22_050)

    with pytest.raises(PiperProviderError, match="does not match"):
        provider.synthesize(request)


def test_resamples_native_piper_rate_to_requested_output_rate(piper_server: str) -> None:
    """Convert Piper's 22.05-kHz WAV to the requested 16-kHz output."""
    provider = make_provider(piper_server)
    request = TTSRequest("CAEVRIS", "de-DE", "de_DE-thorsten-medium", 16_000)

    result = TTSService().synthesize(provider, request)

    assert result.sample_rate == 16_000
    assert result.audio.dtype == np.float32
    assert result.audio.size == round(4 * 16_000 / 22_050)
    assert result.synthesis_text == "Sävris"


def test_tts_service_preserves_original_and_synthesis_text(piper_server: str) -> None:
    """Keep both lexical target and TTS-specific phonetic spelling in the result."""
    provider = make_provider(piper_server)
    result = TTSService().synthesize(
        provider,
        TTSRequest("CAEVRIS", "de-DE", "de_DE-thorsten-medium", 16_000),
    )

    assert result.text == "CAEVRIS"
    assert result.synthesis_text == "Sävris"


def test_rejects_stereo_wav_response(piper_server: str) -> None:
    """Reject WAV responses that do not satisfy the mono provider contract."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22_050)
        wav_file.writeframes(np.zeros(8, dtype="<i2").tobytes())
    FakePiperHandler.wav_response = buffer.getvalue()
    try:
        with pytest.raises(PiperProviderError, match="mono"):
            make_provider(piper_server).synthesize(
                TTSRequest("CAEVRIS", "de-DE", "de_DE-thorsten-medium", 16_000)
            )
    finally:
        FakePiperHandler.wav_response = make_wav()



def test_rejects_unexpected_native_wav_sample_rate(piper_server: str) -> None:
    """Reject server audio whose native rate differs from adapter configuration."""
    provider = make_provider(piper_server)
    FakePiperHandler.wav_response = make_wav(sample_rate=24_000)
    try:
        with pytest.raises(PiperProviderError, match="configured native rate"):
            provider.synthesize(
                TTSRequest("CAEVRIS", "de-DE", "de_DE-thorsten-medium", 16_000)
            )
    finally:
        FakePiperHandler.wav_response = make_wav()

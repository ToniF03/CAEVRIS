
"""Run a live integration test against the local Piper HTTP server."""

from pathlib import Path
import wave

import numpy as np

from caevris_voice.wakenet.piper_http import PiperTTSProvider
from caevris_voice.wakenet.tts import TTSRequest


def main() -> None:
    """Synthesize a wake-word phrase and validate the resulting audio."""
    provider = PiperTTSProvider(
        base_url="http://127.0.0.1:5000",
        voice_id="de_DE-thorsten-medium",
        language="de",
        sample_rate=22_050,
        output_sample_rate=16_000,
        model_version="thorsten-medium",
        length_scale=1.0,
        pronunciation_overrides={"CAEVRIS": "Sävris"},
    )

    print("1. Prüfe Piper-Verbindung ...")
    assert provider.check_health(), "Piper meldet sich nicht als healthy."
    print("   Verbindung erfolgreich.")

    request = TTSRequest(
        text="Hey CAEVRIS",
        language="de",
        voice_id="de_DE-thorsten-medium",
        sample_rate=16_000,
    )

    print("2. Starte Sprachsynthese ...")
    result = provider.synthesize(request)

    print(f"   Aussprachetext: {result.synthesis_text}")
    print(f"   Sample-Rate:    {result.sample_rate} Hz")
    print(f"   Datentyp:       {result.audio.dtype}")
    print(f"   Kanäle:         Mono")
    print(f"   Samples:        {len(result.audio)}")

    assert result.synthesis_text == "Hey Sävris"
    assert result.sample_rate == 16_000
    assert result.audio.dtype == np.float32
    assert result.audio.ndim == 1
    assert len(result.audio) > 0
    assert np.all(np.isfinite(result.audio))
    assert np.max(np.abs(result.audio)) <= 1.0

    duration = len(result.audio) / result.sample_rate
    print(f"   Dauer:          {duration:.3f} Sekunden")

    output_path = Path("piper_live_test.wav")
    pcm = np.clip(result.audio * 32767.0, -32768, 32767)
    pcm = pcm.astype("<i2")

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(result.sample_rate)
        wav_file.writeframes(pcm.tobytes())

    print(f"\n3. WAV-Datei erstellt: {output_path.resolve()}")
    print("Alle Integrationsprüfungen bestanden.")


if __name__ == "__main__":
    main()

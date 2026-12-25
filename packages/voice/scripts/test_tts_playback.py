"""Run an end-to-end Piper TTS to audio-output integration test."""

from __future__ import annotations

import argparse
import sys

from caevris_voice.audio.output_device import list_output_devices
from caevris_voice.audio.playback import PlaybackEngine
from caevris_voice.wakenet.piper_http import PiperTTSProvider
from caevris_voice.wakenet.tts import TTSRequest, TTSService


def parse_arguments() -> argparse.Namespace:
    """Parse settings for the local Piper and playback integration test."""
    parser = argparse.ArgumentParser(
        description="Synthesize speech with Piper and play it through an output device."
    )
    parser.add_argument("--host", default="http://127.0.0.1:5000",
                        help="Piper HTTP server base URL.")
    parser.add_argument("--device", type=int, default=None,
                        help="Output-device index; default selects the system default.")
    parser.add_argument("--volume", type=float, default=0.65,
                        help="Playback volume from 0.0 to 1.0 (default: 0.65).")
    parser.add_argument("--text", default="Hallo CAEVRIS. Ich bin bereit.",
                        help="Text to synthesize and play.")
    parser.add_argument("--voice", default="de_DE-thorsten-medium",
                        help="Piper voice identifier.")
    parser.add_argument("--native-rate", type=int, default=22050,
                        help="Native sample rate of the Piper voice.")
    parser.add_argument("--output-rate", type=int, default=16000,
                        help="Sample rate requested by CAEVRIS.")
    return parser.parse_args()


def main() -> int:
    """Run health check, synthesis, device discovery, and real playback."""
    args = parse_arguments()

    print("=== CAEVRIS TTS -> Playback Integrationstest ===")
    provider = PiperTTSProvider(
        base_url=args.host,
        voice_id=args.voice,
        language="de",
        sample_rate=args.native_rate,
        output_sample_rate=args.output_rate,
        model_version="thorsten-medium",
        length_scale=1.0,
        pronunciation_overrides={"CAEVRIS": "Sävris"},
    )

    try:
        if not provider.check_health():
            print("FEHLER: Piper meldet keinen gesunden Status.")
            return 1
    except Exception as exc:
        print(f"FEHLER: Piper ist nicht erreichbar: {exc}")
        print("Läuft der Piper-HTTP-Server auf", args.host, "?")
        return 1
    print("[OK] Piper-Server erreichbar.")

    try:
        devices = list_output_devices()
    except Exception as exc:
        print(f"FEHLER beim Ermitteln der Ausgabegeräte: {exc}")
        return 1

    if not devices:
        print("FEHLER: Es wurden keine Audio-Ausgabegeräte gefunden.")
        return 1

    print("\nVerfügbare Ausgabegeräte:")
    for output_device in devices:
        default_marker = " (Systemstandard)" if output_device.index == _default_output_index() else ""
        print(
            f"  [{output_device.index}] {output_device.name} "
            f"— {output_device.max_output_channels} Kanal/Kanäle, "
            f"{output_device.default_samplerate:.0f} Hz, "
            f"{output_device.hostapi}{default_marker}"
        )

    if args.device is not None and not any(d.index == args.device for d in devices):
        print(f"FEHLER: Gerät {args.device} ist kein verfügbares Ausgabegerät.")
        return 2

    request = TTSRequest(
        text=args.text,
        language="de",
        voice_id=args.voice,
        sample_rate=args.output_rate,
    )

    print("\nSynthese läuft …")
    try:
        result = TTSService().synthesize(provider, request)
    except Exception as exc:
        print(f"FEHLER bei der TTS-Synthese: {exc}")
        return 1

    duration_seconds = result.audio.size / result.sample_rate
    print("[OK] TTS-Ergebnis validiert.")
    print(f"  Originaltext:  {result.text}")
    print(f"  Synthesetext:  {result.synthesis_text}")
    print(f"  Provider:      {result.provider_name}")
    print(f"  Modell:        {result.model_name} ({result.model_version})")
    print(f"  Sample-Rate:   {result.sample_rate} Hz")
    print(f"  Dauer:         {duration_seconds:.2f} s")
    print(f"  Samples:       {result.audio.size:,}")

    engine = PlaybackEngine(device=args.device, volume=args.volume)
    try:
        print("\nWiedergabe startet …")
        engine.play(result)
        completed = engine.wait(timeout=duration_seconds + 15.0)
        if not completed:
            print("FEHLER: Wiedergabe hat das Zeitlimit überschritten.")
            engine.stop(wait=True, timeout=3.0)
            return 1

        if engine.last_error is not None:
            print(f"FEHLER bei der Audioausgabe: {engine.last_error}")
            return 1

        print("[OK] Audio wurde ohne gemeldeten Backend-Fehler abgespielt.")
        print("=== Integrationstest erfolgreich ===")
        return 0
    finally:
        engine.close(timeout=3.0)


def _default_output_index() -> int | None:
    """Return the default output index when sounddevice exposes it."""
    try:
        import sounddevice as sd
        default_device = sd.default.device
        if default_device is None:
            return None
        output_index = default_device[1]
        return int(output_index) if output_index is not None and output_index >= 0 else None
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())

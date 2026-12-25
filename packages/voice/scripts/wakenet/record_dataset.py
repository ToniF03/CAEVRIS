"""Interactive command-line recorder for the CAEVRIS WakeNet dataset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from caevris_voice.wakenet.dataset.recorder import WakeNetDatasetRecorder
from caevris_voice.wakenet.dataset.schema import (
    RecordingMetadata,
    SampleLabel,
    SpeakerMetadata,
)


def prompt_non_empty(message: str) -> str:
    """Prompt until the user supplies a non-empty value."""
    while True:
        value = input(message).strip()
        if value:
            return value
        print("Bitte einen Wert eingeben.")


def show_recording_countdown(seconds: int = 3) -> None:
    """Display a visible countdown and a clear recording-start signal."""
    if seconds < 1:
        raise ValueError("Countdown must be at least one second.")

    print("\nAufnahme beginnt in:")
    for remaining in range(seconds, 0, -1):
        print(f"  >>> {remaining} <<<", flush=True)
        time.sleep(1)

    print("\n" + "=" * 48, flush=True)
    print(">>> AUFNAHME LÄUFT JETZT – JETZT SPRECHEN! <<<", flush=True)
    print("=" * 48 + "\n", flush=True)


def record_one_sample(recorder: WakeNetDatasetRecorder, device: int | None) -> None:
    """Collect metadata, record one sample, and persist it to the dataset."""
    print("\nAufnahmeart:")
    print("  1 - CAEVRIS (Wake Word)")
    print("  2 - Negativbeispiel")
    choice = input("Auswahl [1/2]: ").strip()
    if choice not in {"1", "2"}:
        raise ValueError("Ungültige Auswahl.")

    label = SampleLabel.WAKE_WORD if choice == "1" else SampleLabel.NOT_WAKE_WORD
    speaker = None
    if label is SampleLabel.WAKE_WORD:
        print("\nBitte CAEVRIS wie vereinbart als „SEW-ris“ aussprechen.")
        speaker_id = prompt_non_empty("Sprecher-ID (z. B. speaker-01): ")
        consent = input("Liegt die Einwilligung zur Aufnahme vor? [j/N]: ").strip().lower()
        if consent not in {"j", "ja", "y", "yes"}:
            raise ValueError("Ohne bestätigte Einwilligung wird nicht aufgenommen.")
        speaker = SpeakerMetadata(speaker_id=speaker_id, consent_confirmed=True)
    else:
        speaker_id = input("Sprecher-ID (leer bei Umgebungsgeräusch): ").strip()
        if speaker_id:
            consent = input("Liegt die Einwilligung zur Aufnahme vor? [j/N]: ").strip().lower()
            if consent not in {"j", "ja", "y", "yes"}:
                raise ValueError("Ohne bestätigte Einwilligung wird nicht aufgenommen.")
            speaker = SpeakerMetadata(speaker_id=speaker_id, consent_confirmed=True)

    session_id = prompt_non_empty("Session-ID: ")
    environment = prompt_non_empty("Umgebung (z. B. quiet_room): ")
    microphone = prompt_non_empty("Mikrofon: ")
    speaking_style = prompt_non_empty("Sprechstil/Geräuschart: ")
    distance_text = input("Abstand in Metern (leer = unbekannt): ").strip()
    distance_m = float(distance_text) if distance_text else None
    duration = float(input("Aufnahmedauer in Sekunden [2.0]: ").strip() or "2.0")

    print(f"Aufnahmedauer: {duration:.1f} Sekunden")
    input("Drücke ENTER, sobald du bereit bist ...")
    show_recording_countdown(seconds=3)
    audio = recorder.capture_microphone(duration, device=device)
    print("\n>>> AUFNAHME BEENDET <<<", flush=True)

    metadata = RecordingMetadata(
        session_id=session_id,
        environment=environment,
        microphone=microphone,
        speaking_style=speaking_style,
        duration_seconds=audio.size / 16_000,
        distance_m=distance_m,
    )
    sample = recorder.save_sample(
        audio,
        label=label,
        recording=metadata,
        speaker=speaker,
    )
    print(f"\nGespeichert: {sample.relative_path}")
    print(f"Sample-ID: {sample.sample_id}")
    print(f"SHA-256: {sample.recording.checksum_sha256}")


def main() -> None:
    """Parse CLI arguments and run the interactive recording loop."""
    parser = argparse.ArgumentParser(description="Record CAEVRIS WakeNet dataset samples.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/wakenet"),
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Input device index; omit to use the system default.",
    )
    args = parser.parse_args()

    recorder = WakeNetDatasetRecorder(args.output)
    print("CAEVRIS WakeNet Dataset Recorder")
    print("Format: 16 kHz, mono, WAV PCM16")
    while True:
        try:
            record_one_sample(recorder, args.device)
        except (ValueError, RuntimeError) as exc:
            print(f"\nAufnahme abgebrochen: {exc}")
        again = input("\nWeitere Aufnahme? [J/n]: ").strip().lower()
        if again in {"n", "nein", "no"}:
            break


if __name__ == "__main__":
    main()

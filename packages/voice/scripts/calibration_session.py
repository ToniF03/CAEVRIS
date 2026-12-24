
"""Controlled microphone calibration session for CAEVRIS."""

import argparse
import json
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16000
CHANNELS = 1

CALIBRATION_STEPS = [
    {
        "name": "silence",
        "duration": 3.0,
        "instruction": "Please remain completely silent. Do not speak.",
    },
    {
        "name": "normal",
        "duration": 5.0,
        "instruction": "Speak normally and say CAEVRIS multiple times.",
    },
    {
        "name": "whisper",
        "duration": 5.0,
        "instruction": "Whisper CAEVRIS many times.",
    },
    {
        "name": "distance",
        "duration": 5.0,
        "instruction": "Go to a distance of about one meter and speak normally.",
    },
]


def record_segment(
    duration: float,
    device: int | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Record one mono audio segment from the selected input device."""
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive.")

    recording = sd.rec(
        frames=round(duration * sample_rate),
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype="float32",
        device=device,
    )

    sd.wait()

    audio = recording[:, 0].copy()

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise RuntimeError("Recording is empty or contains invalid samples.")

    return audio


def save_wav(
    audio: np.ndarray,
    output_path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Save mono floating-point audio as a 16-bit PCM WAV file."""
    signal = np.asarray(audio, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Expected a non-empty mono audio signal.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains non-finite values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    pcm = np.round(
        np.clip(signal, -1.0, 1.0) * 32767.0
    ).astype("<i2")

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)  # pylint: disable=no-member
        wav_file.setsampwidth(2)  # pylint: disable=no-member
        wav_file.setframerate(sample_rate)  # pylint: disable=no-member
        wav_file.writeframes(pcm.tobytes())  # pylint: disable=no-member


def record_calibration_session(
    output_dir: Path,
    device: int | None = None,
    countdown_seconds: int = 3,
) -> dict:
    """Record all calibration conditions and save a session manifest."""
    if countdown_seconds < 0:
        raise ValueError("Countdown must not be negative.")

    output_dir.mkdir(parents=True, exist_ok=True)

    session = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "format": "PCM_16",
        "device_index": device,
        "segments": [],
    }

    print("\n======================================")
    print("       CAEVRIS AUDIO CALIBRATION")
    print("======================================")
    print("Keep the microphone position unchanged")
    print("except during the distance test.\n")

    for step in CALIBRATION_STEPS:
        print(f"\n--- {step['name'].upper()} ---")
        print(step["instruction"])

        input("Press ENTER when ready...")

        for remaining in range(countdown_seconds, 0, -1):
            print(f"Recording starts in {remaining}...")
            time.sleep(1)

        print(f"Recording {step['duration']:.1f} seconds...")

        audio = record_segment(
            duration=step["duration"],
            device=device,
        )

        filename = f"{step['name']}.wav"
        output_path = output_dir / filename

        save_wav(audio, output_path)

        segment_metadata = {
            "name": step["name"],
            "filename": filename,
            "duration_seconds": len(audio) / SAMPLE_RATE,
            "sample_count": len(audio),
            "instruction": step["instruction"],
        }

        session["segments"].append(segment_metadata)

        print(f"Saved: {output_path}")

        # Allow the recording device and room to settle between segments.
        time.sleep(1)

    manifest_path = output_dir / "session.json"

    manifest_path.write_text(
        json.dumps(session, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n======================================")
    print("Calibration session completed.")
    print(f"Output directory: {output_dir}")
    print(f"Session manifest: {manifest_path}")
    print("======================================")

    return session


def main() -> None:
    """Parse command-line arguments and start a calibration session."""
    parser = argparse.ArgumentParser(
        description="CAEVRIS controlled audio calibration"
    )

    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Audio input device index.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/calibration"),
        help="Directory for calibration recordings.",
    )

    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Countdown duration before each recording.",
    )

    args = parser.parse_args()

    record_calibration_session(
        output_dir=args.output,
        device=args.device,
        countdown_seconds=args.countdown,
    )


if __name__ == "__main__":
    main()

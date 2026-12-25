"""Run a five-phase microphone test and save synchronized WAV/JSONL data."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import list_input_devices
from caevris_voice.pipeline import (
    PipelineController,
    PipelineEventType,
    VADDiagnosticsWriter,
    WavAudioRecorder,
)


PHASES = (
    ("silence", "10 Sekunden ruhig bleiben. Mikrofon und Tisch nicht berühren."),
    ("cat_environment", "Du bleibst still. Deine Katze darf hörbar sein."),
    ("normal_speech", "10 Sekunden in normaler Lautstärke sprechen."),
    ("very_quiet_whisper", "10 Sekunden so leise wie möglich flüstern."),
    ("normal_whisper", "10 Sekunden in deiner normalen Flüsterlautstärke sprechen."),
)


class TestSession:
    """Coordinate pipeline readiness, phase labels, and diagnostic outputs."""

    def __init__(self, output_dir: Path, sample_rate: int) -> None:
        """Open synchronized raw-audio and frame-diagnostic writers."""
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.calibrated = threading.Event()
        self.failed = threading.Event()
        self.recorder = WavAudioRecorder(output_dir / "vad_audio.wav", sample_rate)
        self.diagnostics = VADDiagnosticsWriter(output_dir / "vad_diagnostics.jsonl")

    def on_audio(self, samples, sample_start: int) -> None:
        """Persist each newly consumed microphone chunk as raw PCM audio."""
        self.recorder.write(samples, sample_start)

    def on_frame(self, diagnostic, sample_index: int) -> None:
        """Persist one frame's VAD values with its phase and audio position."""
        self.diagnostics.write(diagnostic, sample_index=sample_index)

    def on_event(self, event) -> None:
        """Print pipeline events and signal calibration or worker failures."""
        print(f"[{event.state.value}] {event.type.value}")
        if event.type in (
            PipelineEventType.CALIBRATION_COMPLETED,
            PipelineEventType.BUFFER_OVERRUN,
            PipelineEventType.ERROR,
        ):
            self.diagnostics.write_event(event.type.value, event.payload)
        if event.type is PipelineEventType.CALIBRATION_COMPLETED:
            print(f"Kalibrierung abgeschlossen: {event.payload}")
            self.calibrated.set()
        elif event.type is PipelineEventType.ERROR:
            print(f"Pipeline-Fehler: {event.payload}")
            self.failed.set()

    def close(self) -> None:
        """Close both output files after the capture pipeline has stopped."""
        self.diagnostics.close()
        self.recorder.close()


def choose_device(preferred_name: str | None):
    """Select a microphone by name or interactively from discovered inputs."""
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("Es wurden keine Audio-Eingabegeräte gefunden.")
    print("Verfügbare Eingabegeräte:")
    for device in devices:
        print(f"  [{device.index}] {device.name} ({device.max_input_channels} Kanäle)")
    if preferred_name:
        match = next((item for item in devices if preferred_name.casefold() in item.name.casefold()), None)
        if match is None:
            raise RuntimeError(f"Kein Eingabegerät enthält '{preferred_name}'.")
        return match
    default_match = next((item for item in devices if "Microphone Array" in item.name), None)
    if default_match is not None:
        print(f"Verwende automatisch: {default_match.name}")
        return default_match
    selected_index = int(input("Bitte Geräteindex eingeben: ").strip())
    selected = next((item for item in devices if item.index == selected_index), None)
    if selected is None:
        raise ValueError("Ungültiger Geräteindex.")
    return selected


def run_phase(writer: VADDiagnosticsWriter, name: str, instruction: str, duration: float) -> None:
    """Mark a test phase, provide a short countdown, and record its duration."""
    print(f"\n=== {name.upper()} ===")
    print(instruction)
    input("Mit Enter beginnt ein 3-Sekunden-Countdown ...")
    for remaining in (3, 2, 1):
        print(f"{remaining} ...", flush=True)
        threading.Event().wait(1.0)
    writer.set_phase(name)
    print("AUFNAHME", flush=True)
    threading.Event().wait(duration)
    print(f"Phase '{name}' abgeschlossen ({duration:.1f} s).")


def parse_args() -> argparse.Namespace:
    """Parse optional device, duration, and output-directory overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Teilstring des Mikrofon-Namens")
    parser.add_argument("--duration", type=float, default=10.0, help="Dauer jeder Testphase in Sekunden")
    parser.add_argument("--output", type=Path, default=Path("logs"), help="Ausgabeordner (Standard: logs)")
    return parser.parse_args()


def main() -> None:
    """Run calibration followed by silence, cat, speech, and whisper phases."""
    args = parse_args()
    if args.duration <= 0:
        raise ValueError("Die Phasendauer muss positiv sein.")
    device = choose_device(args.device)
    print(f"\nMikrofon: {device.name}")
    print("Die WAV-Datei enthält auch die anfängliche Kalibrierung.")

    session = TestSession(args.output, sample_rate=16_000)
    controller = PipelineController(
        audio_config=AudioConfig(sample_rate=16_000, channels=1, block_size=320),
        input_device=device,
        on_event=session.on_event,
        on_frame_diagnostic=session.on_frame,
        on_audio_chunk=session.on_audio,
    )
    try:
        controller.start()
        print("Kalibriere Mikrofon. Bitte zunächst ruhig bleiben ...")
        if not session.calibrated.wait(timeout=15.0):
            raise TimeoutError("Die VAD-Kalibrierung wurde nicht rechtzeitig abgeschlossen.")
        for name, instruction in PHASES:
            if session.failed.is_set():
                raise RuntimeError("Die Pipeline ist während des Tests fehlgeschlagen.")
            run_phase(session.diagnostics, name, instruction, args.duration)
        session.diagnostics.set_phase("completed")
    except KeyboardInterrupt:
        print("\nTest durch Benutzer abgebrochen.")
    finally:
        stopped = controller.stop(timeout=5.0)
        session.close()
        if not stopped:
            print("WARNUNG: Pipeline-Worker hat nicht rechtzeitig beendet.")
    if controller.error:
        raise RuntimeError("Pipeline-Fehler") from controller.error
    print("\nTest beendet.")
    print(f"WAV:  {args.output / 'vad_audio.wav'} ({session.recorder.samples_written} Samples)")
    print(f"JSONL: {args.output / 'vad_diagnostics.jsonl'}")
    print(f"Clipped Samples: {session.recorder.clipped_samples}")


if __name__ == "__main__":
    main()

"""Capture manually marked cat vocalizations for the CAEVRIS speech classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import threading
import time

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import list_input_devices
from caevris_voice.pipeline import (
    PipelineConfig,
    PipelineController,
    PipelineEventType,
    VADDiagnosticsWriter,
    WavAudioRecorder,
)


class CaptureSession:
    """Own the synchronized WAV, JSONL, and session-manifest outputs."""

    def __init__(self, directory: Path, sample_rate: int) -> None:
        """Create all session outputs and initialize event synchronization."""
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=False)
        self.audio_path = directory / "audio.wav"
        self.diagnostics_path = directory / "diagnostics.jsonl"
        self.manifest_path = directory / "session.json"
        self.recorder = WavAudioRecorder(self.audio_path, sample_rate)
        self.diagnostics = VADDiagnosticsWriter(self.diagnostics_path)
        self.calibrated = threading.Event()
        self.failed = threading.Event()
        self.phase_markers: list[dict[str, object]] = []
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.sample_rate = sample_rate

    def on_audio(self, samples, sample_start: int) -> None:
        """Persist one microphone chunk at its absolute ring-buffer position."""
        self.recorder.write(samples, int(sample_start))

    def on_frame(self, diagnostic, sample_index: int) -> None:
        """Persist a VAD frame and its absolute WAV sample position."""
        self.diagnostics.write(diagnostic, sample_index=int(sample_index))

    def on_event(self, event) -> None:
        """Persist pipeline events and signal calibration or worker errors."""
        self.diagnostics.write_event(event.type.value, event.payload)
        if event.type is PipelineEventType.CALIBRATION_COMPLETED:
            self.calibrated.set()
        elif event.type is PipelineEventType.ERROR:
            self.failed.set()

    def mark_phase(
        self,
        controller: PipelineController,
        phase: str,
        *,
        note: str | None = None,
    ) -> int:
        """Write a phase boundary and retain it in the session manifest."""
        sample_index = controller.processed_samples
        metadata = {"note": note} if note else None
        self.diagnostics.set_phase(
            phase,
            sample_index=sample_index,
            metadata=metadata,
        )
        self.phase_markers.append({
            "phase": phase,
            "sample_index": sample_index,
            "elapsed_seconds": sample_index / self.sample_rate,
            "note": note,
        })
        return sample_index

    def close(self, controller: PipelineController, device, confirmed: bool) -> dict:
        """Stop writers and save a reproducible manifest with file checksums."""
        self.diagnostics.write_event("capture_confirmation", {
            "cat_audible_confirmed": confirmed,
        })
        self.diagnostics.close()
        self.recorder.close()
        ended_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "schema_version": 1,
            "session_type": "cat_hard_negative_capture",
            "started_at_utc": self.started_at,
            "ended_at_utc": ended_at,
            "audio": {
                "path": self.audio_path.name,
                "sample_rate": self.sample_rate,
                "channels": 1,
                "sample_format": "PCM16_LE",
                "samples": self.recorder.samples_written,
                "duration_seconds": self.recorder.samples_written / self.sample_rate,
                "sha256": sha256_file(self.audio_path),
                "clipped_samples": self.recorder.clipped_samples,
                "inserted_silence_samples": self.recorder.inserted_silence_samples,
                "trimmed_overlap_samples": self.recorder.trimmed_overlap_samples,
            },
            "diagnostics": {
                "path": self.diagnostics_path.name,
                "sha256": sha256_file(self.diagnostics_path),
            },
            "device": {
                "index": device.index,
                "name": device.name,
                "hostapi": device.hostapi,
                "default_samplerate": device.default_samplerate,
            },
            "cat_audible_confirmed": confirmed,
            "phase_markers": self.phase_markers,
            "pipeline_error": repr(controller.error) if controller.error else None,
            "labeling_note": (
                "Cat-event boundaries are manually marked by keyboard input and are approximate. "
                "Review audio before using clips as supervised training labels."
            ),
        }
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_device(preferred_name: str | None):
    """Choose an input device by name or by interactive device index."""
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("Es wurden keine Audio-Eingabegeräte gefunden.")
    print("Verfügbare Mikrofone:")
    for item in devices:
        print(f"  [{item.index}] {item.name} ({item.max_input_channels} Kanäle)")
    if preferred_name:
        match = next(
            (item for item in devices if preferred_name.casefold() in item.name.casefold()),
            None,
        )
        if match is None:
            raise RuntimeError(f"Kein Mikrofon enthält '{preferred_name}'.")
        return match
    default_match = next(
        (item for item in devices if "Microphone Array" in item.name), None
    )
    if default_match is not None:
        print(f"Verwende: {default_match.name}")
        return default_match
    index = int(input("Mikrofonindex: ").strip())
    match = next((item for item in devices if item.index == index), None)
    if match is None:
        raise ValueError("Ungültiger Mikrofonindex.")
    return match


def parse_args() -> argparse.Namespace:
    """Parse capture device, sample rate, event count, and output options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Teilstring des Mikrofon-Namens")
    parser.add_argument(
        "--output", type=Path, default=Path("datasets/vad_classifier/captures"),
        help="Basisordner für neue Aufnahmesitzungen",
    )
    parser.add_argument("--events", type=int, default=3, help="Anzahl markierter Katzenlaute")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--calibration-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    """Record continuous audio and manually mark cat-vocalization windows."""
    args = parse_args()
    if args.events < 1:
        raise ValueError("--events muss mindestens 1 sein.")
    if args.sample_rate != 16_000:
        raise ValueError("Der aktuelle CAEVRIS-VAD-Pfad erwartet 16.000 Hz.")
    if args.calibration_seconds <= 0:
        raise ValueError("--calibration-seconds muss positiv sein.")

    device = choose_device(args.device)
    session_name = datetime.now().strftime("cat_%Y%m%d_%H%M%S")
    session = CaptureSession(args.output / session_name, args.sample_rate)
    controller = PipelineController(
        audio_config=AudioConfig(
            sample_rate=args.sample_rate, channels=1, block_size=320
        ),
        input_device=device,
        pipeline_config=PipelineConfig(calibration_seconds=args.calibration_seconds),
        on_event=session.on_event,
        on_frame_diagnostic=session.on_frame,
        on_audio_chunk=session.on_audio,
    )

    confirmed = False
    try:
        controller.start()
        print("\nAufnahme läuft bereits – auch während der Kalibrierung.")
        print("Bitte zunächst ruhig bleiben.")
        if not session.calibrated.wait(timeout=max(15.0, args.calibration_seconds * 5)):
            raise TimeoutError("VAD-Kalibrierung wurde nicht rechtzeitig abgeschlossen.")
        if session.failed.is_set():
            raise RuntimeError("Pipeline meldet einen Fehler während der Kalibrierung.")

        session.mark_phase(controller, "background_before_cat")
        print("\nHintergrundaufnahme läuft.")
        print("Warte auf einen natürlichen Katzenlaut (Miauen, Fauchen, Schnurren usw.).")
        print("Die Aufnahme läuft kontinuierlich; du musst nichts am Mikrofon verändern.")

        for event_index in range(1, args.events + 1):
            input(
                f"\nWenn Katzenlaut #{event_index} hörbar beginnt, ENTER drücken ... "
            )
            start_sample = session.mark_phase(
                controller,
                f"cat_vocalization_{event_index:02d}",
                note="Manuell markierter Beginn; Tastaturreaktion kann verzögert sein.",
            )
            input("Wenn der Katzenlaut vorbei ist, ENTER drücken ... ")
            end_sample = session.mark_phase(
                controller,
                f"background_after_cat_{event_index:02d}",
                note="Manuell markiertes Ende; etwas Nachlauf bleibt in der WAV erhalten.",
            )
            print(
                f"Markiert: {end_sample - start_sample:,} Samples "
                f"({(end_sample - start_sample) / args.sample_rate:.2f} s)."
            )
            if session.failed.is_set():
                raise RuntimeError("Pipeline meldet einen Aufnahme- oder Verarbeitungsfehler.")

        answer = input("War die Katze während mindestens einer markierten Phase tatsächlich hörbar? [j/N] ")
        confirmed = answer.strip().casefold() in {"j", "ja", "y", "yes"}
        session.mark_phase(
            controller,
            "post_event_background",
            note="Nachlauf und Hintergrundgeräusche.",
        )
        time.sleep(2.0)
    except KeyboardInterrupt:
        print("\nAufnahme durch Benutzer abgebrochen; bisherige Daten werden gespeichert.")
    finally:
        stopped = controller.stop(timeout=30.0)
        while not stopped and controller.is_running:
            time.sleep(0.1)
            stopped = controller.stop(timeout=1.0)
        manifest = session.close(controller, device, confirmed)

    print("\nAufnahme abgeschlossen:")
    print(f"  Ordner:      {session.directory}")
    print(f"  WAV:         {session.audio_path}")
    print(f"  Diagnostik:  {session.diagnostics_path}")
    print(f"  Manifest:    {session.manifest_path}")
    print(f"  Dauer:       {manifest['audio']['duration_seconds']:.2f} s")
    print(f"  Katze bestätigt: {confirmed}")
    if controller.error:
        raise RuntimeError("Pipeline/Recorder meldet einen Fehler.") from controller.error


if __name__ == "__main__":
    main()

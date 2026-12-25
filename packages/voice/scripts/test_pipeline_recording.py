"""Record a five-phase microphone/VAD test for offline analysis."""

from __future__ import annotations

import threading
import time

import numpy as np

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import list_input_devices
from caevris_voice.pipeline import (
    PipelineController,
    PipelineEventType,
    VADDiagnosticsWriter,
    WavAudioRecorder,
)


def main() -> None:
    """Capture calibration plus five timed acoustic test phases."""
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("No audio input devices found.")

    print("Available input devices:")
    for device in devices:
        print(f"  [{device.index}] {device.name} ({device.max_input_channels} channels)")

    selected = next(
        (device for device in devices if "Microphone Array" in device.name),
        devices[0],
    )
    print(f"\nUsing: {selected.name}")
    print("Output files: logs/vad_diagnostics.jsonl and logs/vad_audio.wav")
    calibrated = threading.Event()

    def handle_event(event) -> None:
        """Print important pipeline events and signal calibration completion."""
        print(f"[{event.state.value}] {event.type.value}")
        if event.type is PipelineEventType.CALIBRATION_COMPLETED:
            print(f"  Calibration: {event.payload}")
            calibrated.set()
        elif event.type is PipelineEventType.SPEECH_ENDED:
            segment = event.payload
            rms = float(np.sqrt(np.mean(segment.audio ** 2)))
            print(
                f"  Segment: {segment.duration_seconds:.2f}s | "
                f"Samples: {segment.audio.size} | RMS: {rms:.5f}"
            )
        elif event.type is PipelineEventType.BUFFER_OVERRUN:
            print(f"  WARNING: {event.payload}")

    diagnostics = VADDiagnosticsWriter("logs/vad_diagnostics.jsonl")
    recorder = WavAudioRecorder("logs/vad_audio.wav", sample_rate=16_000)
    controller = PipelineController(
        audio_config=AudioConfig(sample_rate=16_000, block_size=320),
        input_device=selected,
        on_event=handle_event,
        on_frame_diagnostic=diagnostics.write,
        on_audio_chunk=recorder.write,
    )

    try:
        controller.start()
        if not calibrated.wait(timeout=10.0):
            raise TimeoutError("VAD calibration did not complete within 10 seconds")

        phases = [
            ("1/5: SILENCE", "Stay completely quiet; do not touch the microphone."),
            ("2/5: CAT / ENVIRONMENT", "Stay silent; let the cat/environment be audible."),
            ("3/5: NORMAL SPEECH", "Speak normally for the full phase."),
            ("4/5: VERY QUIET WHISPER", "Whisper as quietly as possible."),
            ("5/5: NORMAL WHISPER", "Whisper at your usual whisper volume."),
        ]
        print("\nCalibration complete. Start the five phases now.")
        print("Each phase lasts exactly 10 seconds; total test: 50 seconds.")
        for title, instruction in phases:
            print(f"\n{title} — {instruction}")
            time.sleep(10.0)

    except KeyboardInterrupt:
        print("\nTest interrupted by user.")
    finally:
        controller.stop()
        diagnostics.close()
        recorder.close()

    if controller.error:
        print(f"Pipeline error: {controller.error}")
    else:
        print("Recording complete.")
        print(f"WAV samples: {recorder.samples_written}")
        print("Upload both logs/vad_diagnostics.jsonl and logs/vad_audio.wav.")


if __name__ == "__main__":
    main()

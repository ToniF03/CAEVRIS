
"""Run a hardware smoke test for the CAEVRIS audio pipeline."""

import time

import numpy as np

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import list_input_devices
from caevris_voice.pipeline import (
    PipelineController,
    PipelineEventType,
    VADDiagnosticsWriter,
)


def handle_event(event) -> None:
    """Print pipeline events and speech segment diagnostics."""
    print(f"[{event.state.value}] {event.type.value}")

    if event.type is PipelineEventType.CALIBRATION_COMPLETED:
        print(f"  Calibration: {event.payload}")

    if event.type is PipelineEventType.SPEECH_ENDED:
        segment = event.payload
        rms = float(np.sqrt(np.mean(segment.audio ** 2)))

        print(
            f"  Segment: {segment.duration_seconds:.2f}s | "
            f"Samples: {segment.audio.size} | "
            f"RMS: {rms:.5f}"
        )

    elif event.type is PipelineEventType.BUFFER_OVERRUN:
        print(f"  WARNING: {event.payload}")


def main() -> None:
    """Select an input device and run the pipeline for 30 seconds."""
    devices = list_input_devices()

    if not devices:
        raise RuntimeError("No audio input devices found.")

    print("Available input devices:")
    for device in devices:
        print(
            f"  [{device.index}] {device.name} "
            f"({device.max_input_channels} channels)"
        )

    selected = next(
        device
        for device in devices
        if "Microphone Array" in device.name
    )
    print(f"\nUsing: {selected.name}")
    print("Keep quiet during the initial calibration.")

    diagnostics = VADDiagnosticsWriter("logs/vad_diagnostics.jsonl")

    controller = PipelineController(
        audio_config=AudioConfig(
            sample_rate=16_000,
            block_size=320,
        ),
        input_device=selected,
        on_event=handle_event,
        on_frame_diagnostic=diagnostics.write,
    )

    try:
        controller.start()
        time.sleep(40)

    except KeyboardInterrupt:
        print("\nStopping test...")

    finally:
        controller.stop()
        diagnostics.close()

    if controller.error:
        print(f"Pipeline error: {controller.error}")
    else:
        print("Pipeline stopped successfully.")


if __name__ == "__main__":
    main()

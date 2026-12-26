"""Record a local environmental audio session to PCM16 WAV."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import time

from caevris_voice.audio.device import list_input_devices
from caevris_voice.environmental.collector import CaptureConfig, EnvironmentalAudioCollector


def parse_args() -> argparse.Namespace:
    """Parse microphone selection and recording duration options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=None, help="Input device index.")
    parser.add_argument("--duration", type=float, default=1800.0, help="Maximum duration in seconds.")
    parser.add_argument("--output", type=Path, default=Path("datasets/environmental/raw/session.wav"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def main() -> int:
    """List devices, record until timeout or Ctrl+C, and report integrity."""
    args = parse_args()
    if args.duration <= 0:
        raise SystemExit("--duration must be positive.")
    devices = list_input_devices()
    print("Available input devices:")
    for device in devices:
        print(f"  [{device.index}] {device.name} ({device.hostapi})")
    if args.device is None:
        raise SystemExit(
            "Pass --device with the microphone index shown above. "
            "Do not assume device 0 is the physical microphone."
        )
    selected_index = args.device
    if not any(item.index == selected_index for item in devices):
        raise SystemExit(f"Input device {selected_index} is not available.")

    collector = EnvironmentalAudioCollector(CaptureConfig(
        sample_rate=args.sample_rate,
        device_index=selected_index,
    ))
    print(f"\nRecording to: {args.output}")
    print("Press Ctrl+C to stop early.")
    collector.start(args.output)
    started = time.monotonic()
    try:
        while time.monotonic() - started < args.duration:
            elapsed = time.monotonic() - started
            print(f"\rRecording: {elapsed:7.1f}s / {args.duration:.1f}s", end="", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping capture...")
    result = collector.stop()
    print("\nCapture completed.")
    print(f"Duration: {result.duration_seconds:.2f}s")
    print(f"Samples: {result.sample_count}")
    print(f"Dropped blocks: {result.dropped_blocks}")
    print(f"WAV: {result.wav_path}")
    print(f"Metadata: {result.metadata_path}")
    if result.dropped_blocks:
        print("WARNING: capture has gaps; do not treat it as gap-free training audio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

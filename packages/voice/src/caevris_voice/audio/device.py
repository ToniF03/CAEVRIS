
"""Audio device discovery and selection utilities."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioDevice:
    """Represent an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    hostapi: str


def list_input_devices() -> list[AudioDevice]:
    """Return all audio devices that support audio input.

    Raises:
        RuntimeError: If the optional sounddevice dependency is missing.
    """
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Audio support is not installed. "
            "Install the 'audio' extra for caevris-voice."
        ) from exc

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    input_devices = []

    for index, device in enumerate(devices):
        input_channels = int(device["max_input_channels"])

        if input_channels <= 0:
            continue

        hostapi_index = int(device["hostapi"])
        hostapi_name = hostapis[hostapi_index]["name"]

        input_devices.append(
            AudioDevice(
                index=index,
                name=device["name"],
                max_input_channels=input_channels,
                default_samplerate=float(device["default_samplerate"]),
                hostapi=hostapi_name,
            )
        )

    return input_devices

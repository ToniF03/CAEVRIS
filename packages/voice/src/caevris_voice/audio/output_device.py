"""Audio output device discovery for CAEVRIS."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioOutputDevice:
    """Describe an audio device that supports output."""

    index: int
    name: str
    max_output_channels: int
    default_samplerate: float
    hostapi: str


def list_output_devices() -> list[AudioOutputDevice]:
    """Return all devices that support audio output.

    Raises:
        RuntimeError: If the optional sounddevice dependency is unavailable.
    """
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Audio output support is not installed. "
            "Install the 'audio' extra for caevris-voice."
        ) from exc

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    output_devices: list[AudioOutputDevice] = []

    for index, device in enumerate(devices):
        output_channels = int(device["max_output_channels"])
        if output_channels <= 0:
            continue

        hostapi_index = int(device["hostapi"])
        output_devices.append(
            AudioOutputDevice(
                index=index,
                name=str(device["name"]),
                max_output_channels=output_channels,
                default_samplerate=float(device["default_samplerate"]),
                hostapi=str(hostapis[hostapi_index]["name"]),
            )
        )

    return output_devices

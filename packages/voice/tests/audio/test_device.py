
"""Tests for audio device discovery."""

from caevris_voice.audio.device import (
    AudioDevice,
    list_input_devices,
)


def test_audio_device_creation():
    """Verify that audio device metadata is stored correctly."""
    device = AudioDevice(
        index=0,
        name="Test Microphone",
        max_input_channels=2,
        default_samplerate=48000.0,
        hostapi="WASAPI",
    )

    assert device.index == 0
    assert device.name == "Test Microphone"
    assert device.max_input_channels == 2
    assert device.default_samplerate == 48000.0
    assert device.hostapi == "WASAPI"


def test_list_input_devices():
    """Verify that available input devices can be enumerated."""
    devices = list_input_devices()

    assert isinstance(devices, list)

    for device in devices:
        assert isinstance(device, AudioDevice)
        assert device.max_input_channels > 0

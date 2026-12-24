
"""Tests for the CAEVRIS audio stream."""

import pytest

from caevris_voice.audio.config import AudioConfig
from caevris_voice.audio.device import AudioDevice
from caevris_voice.audio.stream import AudioStream


def test_stream_initialization():
    """Verify that an audio stream initializes correctly."""
    config = AudioConfig()

    device = AudioDevice(
        index=0,
        name="Test Microphone",
        max_input_channels=1,
        default_samplerate=16000.0,
        hostapi="WASAPI",
    )

    stream = AudioStream(config, device)

    assert stream.is_running is False
    assert stream.overflow_count == 0
    assert stream.callback_error_count == 0


def test_stream_start_stop():
    """Verify that a stream can start and stop using a real device."""
    devices = __import__(
        "caevris_voice.audio.device",
        fromlist=["list_input_devices"],
    ).list_input_devices()

    if not devices:
        pytest.skip("No audio input device available.")

    config = AudioConfig()
    stream = AudioStream(config, devices[0])

    stream.start()

    assert stream.is_running is True

    stream.stop()

    assert stream.is_running is False

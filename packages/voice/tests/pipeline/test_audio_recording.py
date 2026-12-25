"""Tests for the WAV recorder used by VAD diagnostics."""

import wave

import numpy as np
import pytest

from caevris_voice.pipeline.diagnostics import WavAudioRecorder


def test_wav_recorder_writes_mono_pcm16(tmp_path):
    """Write float32 samples as a valid mono PCM16 WAV file."""
    path = tmp_path / "audio.wav"
    with WavAudioRecorder(path, 16_000) as recorder:
        recorder.write(np.array([0.0, 0.5, -0.5], dtype=np.float32), 0)
    with wave.open(str(path), "rb") as source:
        assert source.getnchannels() == 1
        assert source.getsampwidth() == 2
        assert source.getframerate() == 16_000
        assert source.getnframes() == 3


def test_wav_recorder_rejects_non_mono_audio(tmp_path):
    """Reject multi-dimensional chunks instead of flattening channels."""
    recorder = WavAudioRecorder(tmp_path / "audio.wav", 16_000)
    try:
        with pytest.raises(ValueError):
            recorder.write(np.zeros((2, 2), dtype=np.float32), 0)
    finally:
        recorder.close()


def test_wav_recorder_rejects_non_finite_audio(tmp_path):
    """Reject NaN and infinite samples before PCM conversion."""
    recorder = WavAudioRecorder(tmp_path / "audio.wav", 16_000)
    try:
        with pytest.raises(ValueError):
            recorder.write(np.array([np.nan], dtype=np.float32), 0)
    finally:
        recorder.close()

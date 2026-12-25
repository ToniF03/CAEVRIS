"""Tests for raw WAV recording and audio pipeline callbacks."""

import wave

import numpy as np
import pytest

from caevris_voice.pipeline.audio_recording import WavAudioRecorder


def test_wav_recorder_writes_mono_pcm16(tmp_path):
    """Write valid mono PCM16 samples with the requested sample rate."""
    path = tmp_path / "nested" / "capture.wav"
    with WavAudioRecorder(path, 16_000) as recorder:
        recorder.write(np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32), 0)
        assert recorder.samples_written == 5
        assert recorder.clipped_samples == 0
    with wave.open(str(path), "rb") as audio_file:
        assert audio_file.getnchannels() == 1
        assert audio_file.getsampwidth() == 2
        assert audio_file.getframerate() == 16_000
        assert audio_file.getnframes() == 5


def test_wav_recorder_clips_out_of_range_samples(tmp_path):
    """Clip samples outside normalized float range and count them."""
    with WavAudioRecorder(tmp_path / "capture.wav", 16_000) as recorder:
        recorder.write(np.array([-1.5, 0.25, 1.5], dtype=np.float32))
        assert recorder.clipped_samples == 2


def test_wav_recorder_rejects_non_finite_samples(tmp_path):
    """Reject NaN and infinity instead of corrupting the output recording."""
    with WavAudioRecorder(tmp_path / "capture.wav", 16_000) as recorder:
        with pytest.raises(ValueError, match="finite"):
            recorder.write(np.array([0.0, np.nan], dtype=np.float32))


def test_wav_recorder_rejects_stereo_input(tmp_path):
    """Require mono input because the current CAEVRIS stream is mono."""
    with WavAudioRecorder(tmp_path / "capture.wav", 16_000) as recorder:
        with pytest.raises(ValueError, match="one-dimensional"):
            recorder.write(np.zeros((10, 2), dtype=np.float32))

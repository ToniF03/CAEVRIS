"""Tests for sample-aligned WAV recording and phase-boundary diagnostics."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.pipeline.audio_recording import WavAudioRecorder
from caevris_voice.pipeline.diagnostics import VADDiagnosticsWriter


def test_recorder_inserts_silence_for_sample_gap(tmp_path) -> None:
    """Preserve absolute sample positions when the ring buffer drops audio."""
    path = tmp_path / "audio.wav"
    recorder = WavAudioRecorder(path, 16_000)
    recorder.write(np.array([0.1, 0.2], dtype=np.float32), sample_start=0)
    recorder.write(np.array([0.3, 0.4], dtype=np.float32), sample_start=4)
    recorder.close()

    with wave.open(str(path), "rb") as wav_file:
        samples = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    assert samples.size == 6
    assert np.array_equal(samples[2:4], np.zeros(2, dtype=np.int16))
    assert recorder.inserted_silence_samples == 2
    assert recorder.samples_written == 6


def test_recorder_trims_overlapping_audio(tmp_path) -> None:
    """Avoid duplicating samples when callback chunks overlap in time."""
    path = tmp_path / "audio.wav"
    recorder = WavAudioRecorder(path, 16_000)
    recorder.write(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), sample_start=0)
    recorder.write(np.array([0.3, 0.4, 0.5], dtype=np.float32), sample_start=2)
    recorder.close()

    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getnframes() == 5
    assert recorder.trimmed_overlap_samples == 2


def test_recorder_rejects_write_after_close(tmp_path) -> None:
    """Reject writes after the WAV header has been finalized."""
    recorder = WavAudioRecorder(tmp_path / "audio.wav", 16_000)
    recorder.close()
    with pytest.raises(RuntimeError, match="closed"):
        recorder.write(np.zeros(4, dtype=np.float32), sample_start=0)


def test_diagnostics_phase_marker_contains_sample_position(tmp_path) -> None:
    """Persist phase boundaries with the exact audio sample position."""
    path = tmp_path / "diagnostics.jsonl"
    writer = VADDiagnosticsWriter(path)
    writer.set_phase("cat_vocalization_01", sample_index=32_000, metadata={"manual": True})
    writer.close()
    marker = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert marker["phase"] == "cat_vocalization_01"
    assert marker["sample_index"] == 32_000
    assert marker["metadata"]["manual"] is True

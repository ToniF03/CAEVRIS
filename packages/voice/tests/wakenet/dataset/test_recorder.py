"""Tests for WakeNet dataset recording and persistence."""

import json
import wave

import numpy as np
import pytest

from caevris_voice.wakenet.dataset.recorder import WakeNetDatasetRecorder
from caevris_voice.wakenet.dataset.provenance import OriginType, SampleProvenance
from caevris_voice.wakenet.dataset.schema import (
    RecordingMetadata,
    SampleLabel,
    SpeakerMetadata,
)


def make_recording(duration: float = 0.1) -> RecordingMetadata:
    """Create valid metadata for a short synthetic test recording."""
    return RecordingMetadata(
        session_id="session-01",
        environment="quiet_room",
        microphone="test_microphone",
        speaking_style="normal",
        duration_seconds=duration,
    )


def test_save_sample_writes_pcm16_wav_and_metadata(tmp_path) -> None:
    """Persist audio and verify WAV format, metadata, and checksum."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    audio = np.zeros(1600, dtype=np.float32)
    speaker = SpeakerMetadata("speaker-01", consent_confirmed=True)

    sample = recorder.save_sample(
        audio,
        label=SampleLabel.WAKE_WORD,
        recording=make_recording(),
        speaker=speaker,
        sample_id="positive-001",
    )

    wav_path = tmp_path / sample.relative_path
    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.getframerate() == 16_000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getnframes() == 1600

    metadata_path = tmp_path / "metadata" / "samples" / "positive-001.json"
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["label"] == "wake_word"
    assert payload["recording"]["checksum_sha256"]
    assert payload["provenance"]["origin_type"] == "recorded"
    assert payload["provenance"]["source_id"] == "session-01:positive-001"
    assert payload["provenance"]["leakage_group_id"] == "speaker:speaker-01"
    assert (tmp_path / "metadata" / "speakers" / "speaker-01.json").exists()


def test_positive_sample_requires_speaker_consent(tmp_path) -> None:
    """Reject positive recordings without explicit speaker consent metadata."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    with pytest.raises(ValueError, match="speaker consent"):
        recorder.save_sample(
            np.zeros(1600, dtype=np.float32),
            label=SampleLabel.WAKE_WORD,
            recording=make_recording(),
        )


@pytest.mark.parametrize(
    "audio",
    [
        np.array([], dtype=np.float32),
        np.zeros((100, 2), dtype=np.float32),
        np.array([0.0, np.nan], dtype=np.float32),
        np.array([0.0, 1.2], dtype=np.float32),
    ],
)
def test_save_sample_rejects_invalid_audio(tmp_path, audio) -> None:
    """Reject empty, multichannel, non-finite, or out-of-range audio."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        recorder.save_sample(
            audio,
            label=SampleLabel.NOT_WAKE_WORD,
            recording=make_recording(duration=0.1),
        )


def test_save_sample_rejects_duration_mismatch(tmp_path) -> None:
    """Ensure metadata duration corresponds to the stored sample count."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    with pytest.raises(ValueError, match="duration"):
        recorder.save_sample(
            np.zeros(800, dtype=np.float32),
            label=SampleLabel.NOT_WAKE_WORD,
            recording=make_recording(duration=0.1),
        )


def test_negative_environmental_sample_does_not_need_speaker(tmp_path) -> None:
    """Allow environmental negative examples without speaker metadata."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    sample = recorder.save_sample(
        np.zeros(1600, dtype=np.float32),
        label=SampleLabel.NOT_WAKE_WORD,
        recording=make_recording(),
    )
    assert sample.speaker_id is None
    assert sample.relative_path.startswith("raw/negative/")
    assert sample.provenance is not None
    assert sample.provenance.origin_type is OriginType.ENVIRONMENTAL_RECORDING
    assert sample.provenance.leakage_group_id == "session:session-01"



def test_same_speaker_samples_share_leakage_group(tmp_path) -> None:
    """Group recordings from one speaker to prevent split leakage."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    speaker = SpeakerMetadata("speaker-01", consent_confirmed=True)

    first = recorder.save_sample(
        np.zeros(1600, dtype=np.float32),
        label=SampleLabel.WAKE_WORD,
        recording=make_recording(),
        speaker=speaker,
        sample_id="positive-101",
    )
    second_recording = RecordingMetadata(
        session_id="session-02",
        environment="office",
        microphone="usb_microphone",
        speaking_style="quiet",
        duration_seconds=0.1,
    )
    second = recorder.save_sample(
        np.zeros(1600, dtype=np.float32),
        label=SampleLabel.WAKE_WORD,
        recording=second_recording,
        speaker=speaker,
        sample_id="positive-102",
    )

    assert first.provenance is not None
    assert second.provenance is not None
    assert first.provenance.leakage_group_id == second.provenance.leakage_group_id


def test_save_sample_accepts_explicit_recording_provenance(tmp_path) -> None:
    """Preserve caller-supplied source identifiers and leakage groups."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    speaker = SpeakerMetadata("speaker-02", consent_confirmed=True)
    provenance = SampleProvenance(
        origin_type=OriginType.RECORDED,
        source_id="field-session-7:clip-3",
        leakage_group_id="speaker:speaker-02",
    )

    sample = recorder.save_sample(
        np.zeros(1600, dtype=np.float32),
        label=SampleLabel.WAKE_WORD,
        recording=make_recording(),
        speaker=speaker,
        sample_id="positive-custom",
        provenance=provenance,
    )

    assert sample.provenance == provenance
    metadata_path = tmp_path / "metadata" / "samples" / "positive-custom.json"
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["source_id"] == "field-session-7:clip-3"


def test_recorder_rejects_non_recorded_provenance(tmp_path) -> None:
    """Prevent microphone capture records from being mislabeled as TTS."""
    recorder = WakeNetDatasetRecorder(tmp_path)
    speaker = SpeakerMetadata("speaker-03", consent_confirmed=True)
    invalid_provenance = SampleProvenance(
        origin_type=OriginType.TTS,
        source_id="tts-clip-1",
        leakage_group_id="tts-engine-voice-1",
        provider="ExampleTTS",
        model_name="model",
        voice_id="voice-1",
    )

    with pytest.raises(ValueError, match="incompatible"):
        recorder.save_sample(
            np.zeros(1600, dtype=np.float32),
            label=SampleLabel.WAKE_WORD,
            recording=make_recording(),
            speaker=speaker,
            provenance=invalid_provenance,
        )

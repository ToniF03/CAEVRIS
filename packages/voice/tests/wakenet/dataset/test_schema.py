"""Tests for the CAEVRIS WakeNet dataset schema."""

import pytest

from caevris_voice.wakenet.dataset.schema import (
    DatasetSplit,
    RecordingMetadata,
    SampleLabel,
    SourceType,
    SpeakerMetadata,
    WakeWordSample,
)


def make_recording(**overrides: object) -> RecordingMetadata:
    """Create valid recording metadata and apply selected test overrides."""
    values: dict[str, object] = {
        "session_id": "session-001",
        "environment": "quiet_room",
        "microphone": "usb_microphone",
        "speaking_style": "normal",
        "duration_seconds": 1.2,
    }
    values.update(overrides)
    return RecordingMetadata(**values)  # type: ignore[arg-type]


def test_speaker_metadata_requires_confirmed_consent() -> None:
    """Reject speaker records without confirmed recording consent."""
    with pytest.raises(ValueError, match="confirmed consent"):
        SpeakerMetadata(speaker_id="speaker-01", consent_confirmed=False)


def test_recording_metadata_defaults_to_wavenet_audio_format() -> None:
    """Use the specified 16 kHz mono format by default."""
    recording = make_recording()
    assert recording.sample_rate == 16_000
    assert recording.channels == 1
    assert recording.source_type is SourceType.RECORDED


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sample_rate": 44_100}, "16,000 Hz"),
        ({"channels": 2}, "mono"),
        ({"duration_seconds": 0.0}, "greater than zero"),
        ({"distance_m": -1.0}, "greater than zero"),
        ({"checksum_sha256": "not-a-checksum"}, "64 hexadecimal"),
    ],
)
def test_recording_metadata_rejects_invalid_values(
    overrides: dict[str, object], message: str
) -> None:
    """Reject recording metadata that violates the dataset specification."""
    with pytest.raises((ValueError, TypeError), match=message):
        make_recording(**overrides)


def test_wake_word_sample_serializes_to_json_compatible_data() -> None:
    """Serialize enum values and nested recording metadata as plain values."""
    sample = WakeWordSample(
        sample_id="sample-001",
        relative_path="raw/positive/sample-001.wav",
        label=SampleLabel.WAKE_WORD,
        speaker_id="speaker-01",
        split=DatasetSplit.TRAIN,
        recording=make_recording(),
    )

    result = sample.to_dict()

    assert result["label"] == "wake_word"
    assert result["split"] == "train"
    assert result["recording"]["source_type"] == "recorded"


def test_recorded_wake_word_requires_speaker_id() -> None:
    """Require speaker identity for recorded positive samples."""
    with pytest.raises(ValueError, match="require a speaker_id"):
        WakeWordSample(
            sample_id="sample-002",
            relative_path="raw/positive/sample-002.wav",
            label=SampleLabel.WAKE_WORD,
            recording=make_recording(),
        )


@pytest.mark.parametrize(
    "path",
    [
        "../outside.wav",
        "raw/../../outside.wav",
        "/absolute/path.wav",
        "C:\\outside.wav",
    ],
)
def test_sample_rejects_paths_outside_dataset_root(path: str) -> None:
    """Reject absolute paths and parent-directory traversal."""
    with pytest.raises(ValueError, match="safe path"):
        WakeWordSample(
            sample_id="sample-003",
            relative_path=path,
            label=SampleLabel.NOT_WAKE_WORD,
            recording=make_recording(),
        )


def test_negative_sample_can_be_environmental_without_speaker() -> None:
    """Allow environmental negative samples that have no speaker."""
    sample = WakeWordSample(
        sample_id="noise-001",
        relative_path="raw/negative/noise-001.wav",
        label=SampleLabel.NOT_WAKE_WORD,
        recording=make_recording(speaking_style="environmental"),
    )
    assert sample.speaker_id is None

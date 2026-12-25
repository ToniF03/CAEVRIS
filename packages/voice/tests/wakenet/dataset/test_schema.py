"""Tests for the CAEVRIS WakeNet dataset schema and provenance integration."""

import pytest

from caevris_voice.wakenet.dataset.provenance import (
    OriginType,
    SampleProvenance,
)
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


def make_provenance(
    origin_type: OriginType = OriginType.RECORDED,
    **overrides: object,
) -> SampleProvenance:
    """Create valid provenance metadata for the selected origin type."""
    values: dict[str, object] = {
        "origin_type": origin_type,
        "source_id": "source-001",
        "leakage_group_id": "group-001",
    }
    if origin_type is OriginType.TTS:
        values.update(
            provider="ExampleTTS",
            model_name="multilingual-model",
            voice_id="voice-01",
        )
    elif origin_type is OriginType.PUBLIC_DATASET:
        values.update(provider="Example Corpus", license_name="CC-BY-4.0")
    elif origin_type is OriginType.AUGMENTED:
        values.update(
            parent_sample_id="sample-original",
            augmentation_steps=("gain:-6dB",),
        )
    values.update(overrides)
    return SampleProvenance(**values)  # type: ignore[arg-type]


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
    """Serialize enum values and nested recording and provenance metadata."""
    sample = WakeWordSample(
        sample_id="sample-001",
        relative_path="raw/positive/sample-001.wav",
        label=SampleLabel.WAKE_WORD,
        speaker_id="speaker-01",
        split=DatasetSplit.TRAIN,
        recording=make_recording(),
        provenance=make_provenance(),
    )

    result = sample.to_dict()

    assert result["label"] == "wake_word"
    assert result["split"] == "train"
    assert result["recording"]["source_type"] == "recorded"
    assert result["provenance"]["origin_type"] == "recorded"
    assert result["provenance"]["leakage_group_id"] == "group-001"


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
        provenance=make_provenance(OriginType.ENVIRONMENTAL_RECORDING),
    )
    assert sample.speaker_id is None


def test_synthetic_tts_wake_word_does_not_require_real_speaker_id() -> None:
    """Allow a TTS wake-word sample and retain the synthesis voice identity."""
    sample = WakeWordSample(
        sample_id="tts-001",
        relative_path="raw/positive/tts-001.wav",
        label=SampleLabel.WAKE_WORD,
        recording=make_recording(
            source_type=SourceType.SYNTHETIC,
            microphone="tts_output",
            environment="synthetic",
            speaking_style="normal",
        ),
        provenance=make_provenance(
            OriginType.TTS,
            source_id="tts-job-001",
            leakage_group_id="exampletts-model-voice-01",
            provider="ExampleTTS",
            model_name="multilingual-model",
            voice_id="voice-01",
        ),
    )

    assert sample.speaker_id is None
    assert sample.provenance is not None
    assert sample.provenance.voice_id == "voice-01"


def test_augmented_sample_keeps_parent_leakage_group() -> None:
    """Allow augmentation while preserving the original sample's split group."""
    sample = WakeWordSample(
        sample_id="aug-001",
        relative_path="processed/positive/aug-001.wav",
        label=SampleLabel.WAKE_WORD,
        recording=make_recording(
            source_type=SourceType.SYNTHETIC,
            microphone="augmentation_pipeline",
            environment="processed",
            speaking_style="normal",
        ),
        provenance=make_provenance(
            OriginType.AUGMENTED,
            source_id="augmentation-run-001",
            leakage_group_id="original-recording-001",
            parent_sample_id="original-recording-001",
            augmentation_steps=("gain:-6dB", "room_reverb:small_room"),
        ),
    )

    assert sample.provenance is not None
    assert sample.provenance.leakage_group_id == "original-recording-001"


def test_provenance_must_match_recording_source_type() -> None:
    """Reject contradictory broad source and detailed provenance metadata."""
    with pytest.raises(ValueError, match="incompatible"):
        WakeWordSample(
            sample_id="bad-001",
            relative_path="raw/positive/bad-001.wav",
            label=SampleLabel.WAKE_WORD,
            speaker_id="speaker-01",
            recording=make_recording(source_type=SourceType.RECORDED),
            provenance=make_provenance(OriginType.TTS),
        )


def test_provenance_remains_optional_for_legacy_records() -> None:
    """Keep old dataset records loadable while the metadata migration proceeds."""
    sample = WakeWordSample(
        sample_id="legacy-001",
        relative_path="raw/positive/legacy-001.wav",
        label=SampleLabel.WAKE_WORD,
        speaker_id="speaker-01",
        recording=make_recording(),
    )

    assert sample.provenance is None
    assert sample.to_dict()["provenance"] is None


def test_public_dataset_provenance_matches_public_source_type() -> None:
    """Connect licensed corpus metadata to the matching broad source type."""
    sample = WakeWordSample(
        sample_id="corpus-001",
        relative_path="raw/negative/corpus-001.wav",
        label=SampleLabel.NOT_WAKE_WORD,
        recording=make_recording(source_type=SourceType.LICENSED),
        provenance=make_provenance(
            OriginType.PUBLIC_DATASET,
            provider="Example Corpus",
            license_name="CC-BY-4.0",
        ),
    )

    assert sample.recording.source_type is SourceType.LICENSED

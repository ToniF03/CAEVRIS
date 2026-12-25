"""Tests for WakeNet sample provenance metadata."""

import pytest

from caevris_voice.wakenet.dataset.provenance import OriginType, SampleProvenance


def test_recorded_sample_requires_source_and_leakage_group():
    """Accept a real recording with session-level lineage."""
    provenance = SampleProvenance(
        origin_type=OriginType.RECORDED,
        source_id="session-001",
        leakage_group_id="speaker-001-session-001",
    )

    assert provenance.source_id == "session-001"


def test_tts_sample_requires_provider_model_and_voice():
    """Reject TTS metadata that cannot identify its synthesis configuration."""
    with pytest.raises(ValueError, match="TTS provenance requires"):
        SampleProvenance(
            origin_type=OriginType.TTS,
            source_id="tts-001",
            leakage_group_id="voice-group-001",
            provider="ExampleTTS",
            model_name="multilingual-model",
        )


def test_tts_sample_accepts_complete_metadata():
    """Store the exact TTS configuration used to create an audio sample."""
    provenance = SampleProvenance(
        origin_type=OriginType.TTS,
        source_id="tts-001",
        leakage_group_id="engine-a-voice-17",
        provider="ExampleTTS",
        model_name="multilingual-model",
        model_version="2.1",
        voice_id="voice-17",
    )

    assert provenance.voice_id == "voice-17"


def test_augmented_sample_requires_parent_and_steps():
    """Require traceable source audio and at least one applied transform."""
    with pytest.raises(ValueError, match="parent_sample_id"):
        SampleProvenance(
            origin_type=OriginType.AUGMENTED,
            source_id="aug-001",
            leakage_group_id="original-001",
            augmentation_steps=("room_reverb",),
        )

    with pytest.raises(ValueError, match="augmentation step"):
        SampleProvenance(
            origin_type=OriginType.AUGMENTED,
            source_id="aug-001",
            leakage_group_id="original-001",
            parent_sample_id="original-001",
        )


def test_augmented_sample_accepts_lineage():
    """Keep augmented audio linked to its original sample and split group."""
    provenance = SampleProvenance(
        origin_type=OriginType.AUGMENTED,
        source_id="augmentation-run-004",
        leakage_group_id="original-001",
        parent_sample_id="original-001",
        augmentation_steps=("gain:-6dB", "room_reverb:small_room"),
    )

    assert provenance.parent_sample_id == "original-001"
    assert provenance.leakage_group_id == "original-001"


def test_public_dataset_requires_license():
    """Reject imported public audio without explicit license metadata."""
    with pytest.raises(ValueError, match="license_name"):
        SampleProvenance(
            origin_type=OriginType.PUBLIC_DATASET,
            source_id="dataset-record-9",
            leakage_group_id="dataset-speaker-3",
            provider="Example Corpus",
        )


def test_provenance_json_round_trip():
    """Preserve provenance fields through JSON-compatible serialization."""
    original = SampleProvenance(
        origin_type=OriginType.TTS,
        source_id="tts-002",
        leakage_group_id="provider-model-voice-3",
        provider="ExampleTTS",
        model_name="voice-model",
        model_version="1.0",
        voice_id="voice-3",
    )

    restored = SampleProvenance.from_dict(original.to_dict())

    assert restored == original


def test_empty_identifiers_are_rejected():
    """Require stable identifiers for both source and leakage group."""
    with pytest.raises(ValueError, match="source_id"):
        SampleProvenance(
            origin_type=OriginType.RECORDED,
            source_id=" ",
            leakage_group_id="group-1",
        )

    with pytest.raises(ValueError, match="leakage_group_id"):
        SampleProvenance(
            origin_type=OriginType.RECORDED,
            source_id="recording-1",
            leakage_group_id=" ",
        )

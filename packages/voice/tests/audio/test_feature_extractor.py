
"""Integration tests for the complete feature extraction pipeline."""

import numpy as np
import pytest

from caevris_voice.audio.features.extractor import (
    FeatureConfig,
    FeatureExtractor,
)


def test_default_configuration():
    """Verify that the default configuration uses the expected dimensions."""
    config = FeatureConfig()

    assert config.sample_rate == 16000
    assert config.frame_length_samples == 400
    assert config.hop_length_samples == 160
    assert config.n_fft == 400
    assert config.n_mels == 40


def test_feature_extractor_output_shape():
    """Verify the output dimensions for one second of audio."""
    extractor = FeatureExtractor()

    audio = np.zeros(16000, dtype=np.float32)
    result = extractor.extract(audio)

    assert result.frames.shape == (98, 400)
    assert result.spectrum.power.shape == (98, 201)
    assert result.mel_energies.shape == (98, 40)
    assert result.log_mel.shape == (98, 40)


def test_feature_extractor_output_is_finite():
    """Ensure all extracted features contain finite values."""
    extractor = FeatureExtractor()

    audio = np.random.default_rng(42).normal(
        0.0,
        0.05,
        16000,
    )

    result = extractor.extract(audio)

    assert np.all(np.isfinite(result.log_mel))


def test_feature_extractor_handles_silence():
    """Verify that silence produces finite log-Mel values."""
    extractor = FeatureExtractor()

    result = extractor.extract(np.zeros(16000))

    assert np.all(result.mel_energies == 0)
    assert np.all(result.log_mel == -10.0)


def test_feature_extractor_handles_short_audio():
    """Reject signals shorter than one frame when padding is disabled."""
    extractor = FeatureExtractor()

    with pytest.raises(ValueError):
        extractor.extract(np.zeros(200))


def test_feature_extractor_with_padding():
    """Verify that short signals can be processed when padding is enabled."""
    config = FeatureConfig(pad_end=True)
    extractor = FeatureExtractor(config)

    result = extractor.extract(np.zeros(200))

    assert result.frames.shape == (1, 400)
    assert result.log_mel.shape == (1, 40)


def test_feature_extractor_rejects_stereo_audio():
    """Reject multichannel input because this pipeline expects mono audio."""
    extractor = FeatureExtractor()

    stereo_audio = np.zeros((16000, 2))

    with pytest.raises(ValueError):
        extractor.extract(stereo_audio)


@pytest.mark.parametrize(
    "audio",
    [
        np.array([]),
        np.array([0.0, np.nan, 0.0]),
        np.array([0.0, np.inf, 0.0]),
    ],
)
def test_feature_extractor_rejects_invalid_audio(audio):
    """Reject empty or non-finite audio signals."""
    extractor = FeatureExtractor()

    with pytest.raises(ValueError):
        extractor.extract(audio)


def test_feature_extractor_accepts_custom_configuration():
    """Verify that custom Mel dimensions are reflected in the output."""
    config = FeatureConfig(
        n_mels=20,
        frame_length_ms=25.0,
        hop_length_ms=10.0,
    )

    extractor = FeatureExtractor(config)
    result = extractor.extract(np.zeros(16000))

    assert result.log_mel.shape == (98, 20)


@pytest.mark.parametrize(
    "config",
    [
        FeatureConfig(sample_rate=0),
        FeatureConfig(n_fft=100),
        FeatureConfig(n_mels=0),
        FeatureConfig(frame_length_ms=0),
        FeatureConfig(hop_length_ms=0),
        FeatureConfig(frame_length_ms=25.1),
    ],
)
def test_invalid_feature_config(config):
    """Reject invalid feature extraction configurations."""
    with pytest.raises(ValueError):
        FeatureExtractor(config)

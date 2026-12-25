"""Tests for the causal temporal candidate smoother."""

import pytest

from caevris_voice.audio.temporal_smoothing import TemporalSmoother


def test_isolated_positive_frames_do_not_activate() -> None:
    """Reject isolated positive candidates inside a five-frame window."""
    smoother = TemporalSmoother(window_size=5, activation_ratio=0.6)

    outputs = [smoother.process(value).smoothed_candidate
               for value in (True, False, False, True, False)]

    assert outputs == [False, False, False, False, False]


def test_majority_of_positive_frames_activates() -> None:
    """Activate after the configured positive vote threshold is reached."""
    smoother = TemporalSmoother(window_size=5, activation_ratio=0.6)

    outputs = [smoother.process(value).smoothed_candidate for value in (True, False, True, True)]

    assert outputs[-1] is True


def test_single_negative_frame_does_not_deactivate() -> None:
    """Keep activity through a brief one-frame candidate interruption."""
    smoother = TemporalSmoother(window_size=3, activation_ratio=1.0, release_ratio=0.66)
    for value in (True, True, True):
        smoother.process(value)

    result = smoother.process(False)

    assert result.smoothed_candidate is True


def test_sustained_negative_frames_deactivate() -> None:
    """Deactivate once enough recent frames vote negative."""
    smoother = TemporalSmoother(window_size=3, activation_ratio=1.0, release_ratio=0.66)
    for value in (True, True, True, False):
        smoother.process(value)

    result = smoother.process(False)

    assert result.smoothed_candidate is False


def test_reset_clears_history_and_state() -> None:
    """Ensure reset removes both the active state and prior votes."""
    smoother = TemporalSmoother(window_size=3, activation_ratio=1.0)
    for value in (True, True, True):
        smoother.process(value)

    smoother.reset()

    assert smoother.is_active is False
    assert smoother.process(False).positive_frames == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"window_size": 1.5},
        {"activation_ratio": 0.0},
        {"activation_ratio": 1.1},
        {"release_ratio": 0.0},
        {"release_ratio": float("nan")},
    ],
)
def test_invalid_configuration_is_rejected(kwargs: dict) -> None:
    """Reject invalid window sizes and vote ratios."""
    with pytest.raises(ValueError):
        TemporalSmoother(**kwargs)


def test_non_boolean_candidate_is_rejected() -> None:
    """Require explicit boolean frame candidates."""
    smoother = TemporalSmoother()

    with pytest.raises(TypeError):
        smoother.process(1)  # type: ignore[arg-type]

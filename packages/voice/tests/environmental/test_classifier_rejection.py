"""Tests for validation-calibrated selective environmental classification."""

import numpy as np
import pytest

from caevris_voice.environmental.rejection import (
    evaluate_reject_threshold,
    select_reject_threshold,
)


def test_threshold_reports_coverage_and_selective_accuracy():
    """Only high-confidence predictions contribute to selective accuracy."""
    probabilities = np.array([
        [0.90, 0.10],
        [0.80, 0.20],
        [0.70, 0.30],
        [0.20, 0.80],
    ])
    targets = np.array([0, 0, 1, 1])
    result = evaluate_reject_threshold(probabilities, targets, 0.75)
    assert result["accepted_count"] == 3
    assert result["rejected_count"] == 1
    assert result["coverage"] == pytest.approx(0.75)
    assert result["selective_accuracy"] == pytest.approx(1.0)
    assert result["selective_risk"] == pytest.approx(0.0)


def test_threshold_selection_uses_accuracy_constraint_and_max_coverage():
    """Choose the broadest accepted subset that meets the validation target."""
    probabilities = np.array([
        [0.95, 0.05],
        [0.90, 0.10],
        [0.80, 0.20],
        [0.60, 0.40],
    ])
    targets = np.array([0, 0, 0, 1])
    result = select_reject_threshold(
        probabilities, targets, minimum_accuracy=0.90, minimum_coverage=0.25
    )
    assert result["status"] == "ok"
    assert result["recommended_threshold"] == pytest.approx(0.80)
    assert result["validation_result"]["coverage"] == pytest.approx(0.75)


def test_threshold_selection_reports_no_feasible_operating_point():
    """Do not invent a threshold when validation cannot meet the requested target."""
    probabilities = np.array([[0.70, 0.30], [0.51, 0.49]])
    targets = np.array([1, 1])
    result = select_reject_threshold(
        probabilities, targets, minimum_accuracy=0.95, minimum_coverage=0.5
    )
    assert result["status"] == "no_feasible_threshold"
    assert result["recommended_threshold"] is None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_threshold_rejects_invalid_values(threshold):
    """Reject invalid probability thresholds."""
    with pytest.raises(ValueError, match="threshold"):
        evaluate_reject_threshold(
            np.array([[0.8, 0.2]]), np.array([0]), threshold
        )


def test_rejection_rejects_invalid_probability_rows():
    """Probability vectors must be finite and normalized."""
    with pytest.raises(ValueError, match="sum to 1"):
        evaluate_reject_threshold(np.array([[0.8, 0.8]]), np.array([0]), 0.5)

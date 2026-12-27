"""Validation-only calibration and evaluation for selective classification."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_arrays(probabilities: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate class-probability rows and integer target indices."""
    scores = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.int64)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] < 2:
        raise ValueError("probabilities must have shape [samples, classes] and be non-empty.")
    if labels.shape != (scores.shape[0],):
        raise ValueError("targets must contain one class index per probability row.")
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("probabilities must be finite and non-negative.")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each probability row must sum to 1.")
    if np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("targets contain an out-of-range class index.")
    return scores, labels


def evaluate_reject_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Measure selective accuracy, coverage, and risk at one confidence threshold."""
    scores, labels = _validate_arrays(probabilities, targets)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    predictions = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    accepted = confidence >= threshold
    accepted_count = int(accepted.sum())
    correct_count = int((predictions[accepted] == labels[accepted]).sum())
    coverage = accepted_count / len(labels)
    selective_accuracy = correct_count / accepted_count if accepted_count else None
    return {
        "threshold": float(threshold),
        "sample_count": int(len(labels)),
        "accepted_count": accepted_count,
        "rejected_count": int(len(labels) - accepted_count),
        "coverage": float(coverage),
        "selective_accuracy": (
            float(selective_accuracy) if selective_accuracy is not None else None
        ),
        "selective_risk": (
            float(1.0 - selective_accuracy) if selective_accuracy is not None else None
        ),
        "accepted_correct": correct_count,
    }


def select_reject_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    *,
    minimum_accuracy: float = 0.70,
    minimum_coverage: float = 0.10,
) -> dict[str, Any]:
    """Choose the highest-coverage threshold meeting validation accuracy constraints.

    Threshold selection must use validation data only. If no threshold meets
    both constraints, the returned result explicitly reports that no feasible
    operating point was found rather than silently choosing a weak threshold.
    """
    scores, labels = _validate_arrays(probabilities, targets)
    if not 0.0 < minimum_accuracy <= 1.0:
        raise ValueError("minimum_accuracy must be in (0, 1].")
    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be in (0, 1].")

    confidence = scores.max(axis=1)
    candidates = np.unique(confidence)
    evaluations = [
        evaluate_reject_threshold(scores, labels, float(value))
        for value in candidates
    ]
    feasible = [
        item for item in evaluations
        if item["coverage"] >= minimum_coverage
        and item["selective_accuracy"] is not None
        and item["selective_accuracy"] >= minimum_accuracy
    ]
    if not feasible:
        best = max(
            evaluations,
            key=lambda item: (
                -1.0 if item["selective_accuracy"] is None
                else item["selective_accuracy"],
                item["coverage"],
            ),
        )
        return {
            "status": "no_feasible_threshold",
            "minimum_accuracy": minimum_accuracy,
            "minimum_coverage": minimum_coverage,
            "recommended_threshold": None,
            "best_observed": best,
            "candidate_count": len(evaluations),
        }

    # Maximize coverage first; among ties prefer higher selective accuracy.
    chosen = max(
        feasible,
        key=lambda item: (item["coverage"], item["selective_accuracy"]),
    )
    return {
        "status": "ok",
        "minimum_accuracy": minimum_accuracy,
        "minimum_coverage": minimum_coverage,
        "recommended_threshold": chosen["threshold"],
        "validation_result": chosen,
        "candidate_count": len(evaluations),
    }


def evaluate_with_selected_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate the fixed validation-selected threshold on held-out data."""
    return evaluate_reject_threshold(probabilities, targets, threshold)

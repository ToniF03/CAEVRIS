"""Regression tests for six-class environmental classifier metrics."""

import numpy as np
import pytest

from caevris_voice.environmental.model import LABELS
from caevris_voice.environmental.training import _classification_metrics


def test_macro_metrics_expose_weak_minority_class():
    """Macro metrics weight represented target classes equally."""
    targets = np.asarray([0] * 8 + [1] * 2, dtype=np.int64)
    predictions = np.asarray([0] * 10, dtype=np.int64)
    metrics = _classification_metrics(targets, predictions)
    assert metrics["accuracy"] == 0.8
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] < metrics["accuracy"]
    assert metrics["per_class"][LABELS[1]]["recall"] == 0.0
    assert metrics["evaluated_classes"] == list(LABELS[:2])


def test_metrics_keep_full_six_class_report_when_some_classes_are_absent():
    """Absent target classes remain visible but do not skew macro averages."""
    targets = np.asarray([0, 0, 1, 1], dtype=np.int64)
    predictions = np.asarray([0, 1, 1, 1], dtype=np.int64)
    metrics = _classification_metrics(targets, predictions)
    assert len(metrics["per_class"]) == 6
    assert metrics["per_class"][LABELS[5]]["support"] == 0
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["evaluated_classes"] == list(LABELS[:2])

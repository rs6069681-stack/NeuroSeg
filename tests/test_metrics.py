"""Tests for core/metrics.py."""

from __future__ import annotations

import numpy as np
import pytest

from core.errors import MaskShapeError
from core.metrics import confusion_counts, dice, evaluate, format_metric, iou, sensitivity, specificity


def test_identical_masks_score_one():
    m = np.zeros((10, 10), bool)
    m[2:6, 2:6] = True
    ev = evaluate(m, m)
    assert ev.dice == 1.0 and ev.iou == 1.0 and ev.sensitivity == 1.0 and ev.specificity == 1.0


def test_disjoint_masks_score_zero():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[0:3, 0:3] = True
    b[6:9, 6:9] = True
    ev = evaluate(a, b)
    assert ev.dice == 0.0 and ev.iou == 0.0 and ev.sensitivity == 0.0


def test_hand_calculated_overlap():
    # pred covers columns 0-5 of row 0, truth columns 3-8 -> TP 3, FP 3, FN 3
    pred = np.zeros((2, 10), bool)
    truth = np.zeros((2, 10), bool)
    pred[0, 0:6] = True
    truth[0, 3:9] = True
    tp, fp, fn, tn = confusion_counts(pred, truth)
    assert (tp, fp, fn, tn) == (3, 3, 3, 11)
    assert dice(tp, fp, fn) == pytest.approx(6 / 12)
    assert iou(tp, fp, fn) == pytest.approx(3 / 9)
    assert sensitivity(tp, fn) == pytest.approx(0.5)
    assert specificity(tn, fp) == pytest.approx(11 / 14)


def test_empty_masks_are_undefined_not_perfect():
    e = np.zeros((5, 5), bool)
    ev = evaluate(e, e)
    assert ev.dice is None and ev.iou is None and ev.sensitivity is None
    assert ev.specificity == 1.0
    assert format_metric(ev.dice) == "undefined"


def test_specificity_inside_roi_differs_from_whole_image():
    pred = np.zeros((100, 100), bool)
    truth = np.zeros((100, 100), bool)
    roi = np.zeros((100, 100), bool)
    roi[40:60, 40:60] = True  # small "brain"
    truth[45:50, 45:50] = True
    pred[45:55, 45:55] = True  # 75 false-positive pixels
    whole = evaluate(pred, truth)
    inside = evaluate(pred, truth, roi)
    assert inside.specificity_region == "brain_mask"
    assert inside.specificity < whole.specificity  # background inflates the whole-image value
    assert inside.tn == 400 - 100


def test_shape_mismatch_raises():
    with pytest.raises(MaskShapeError):
        evaluate(np.zeros((5, 5), bool), np.zeros((6, 5), bool))

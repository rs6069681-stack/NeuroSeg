"""
Stage 7 - evaluation against a ground-truth mask.

Only used when the user supplies an annotated mask. All metrics come from
the pixel-wise confusion counts:

    Dice        = 2TP / (2TP + FP + FN)
    IoU         = TP / (TP + FP + FN)
    Sensitivity = TP / (TP + FN)          (recall, true-positive rate)
    Specificity = TN / (TN + FP)          (true-negative rate)

A metric whose denominator is zero is *undefined* and returned as None,
never silently as 0 or 1. Specificity is computed inside the brain mask by
default: over the whole image the black background makes it close to 1.0
for any method, which would be meaningless.
"""

from __future__ import annotations

import numpy as np

from core.models import EvaluationResult
from utils.validation import validate_mask_shape


def confusion_counts(
    pred: np.ndarray, truth: np.ndarray, roi: np.ndarray | None = None
) -> tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN), counted only inside `roi` if given."""
    validate_mask_shape(truth, pred.shape)
    p = pred.astype(bool)
    t = truth.astype(bool)
    if roi is not None:
        validate_mask_shape(roi, pred.shape)
        r = roi.astype(bool)
        p, t = p[r], t[r]
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(~p & ~t))
    return tp, fp, fn, tn


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else float(num) / float(den)


def dice(tp: int, fp: int, fn: int) -> float | None:
    return _ratio(2 * tp, 2 * tp + fp + fn)


def iou(tp: int, fp: int, fn: int) -> float | None:
    return _ratio(tp, tp + fp + fn)


def sensitivity(tp: int, fn: int) -> float | None:
    return _ratio(tp, tp + fn)


def specificity(tn: int, fp: int) -> float | None:
    return _ratio(tn, tn + fp)


def evaluate(pred: np.ndarray, truth: np.ndarray, roi: np.ndarray | None = None) -> EvaluationResult:
    """
    Compare a predicted mask with ground truth.

    TP/FP/FN are counted over the whole image, so ground-truth pixels that the
    brain mask wrongly excluded still count as misses. TN (and so specificity)
    is counted inside `roi` when one is given.
    """
    tp, fp, fn, tn_all = confusion_counts(pred, truth)
    if roi is not None:
        _, _, _, tn = confusion_counts(pred, truth, roi)
        region = "brain_mask"
    else:
        tn = tn_all
        region = "whole_image"
    return EvaluationResult(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        dice=dice(tp, fp, fn),
        iou=iou(tp, fp, fn),
        sensitivity=sensitivity(tp, fn),
        specificity=specificity(tn, fp),
        specificity_region=region,
    )


def format_metric(value: float | None) -> str:
    """Display helper: 0.8123 -> '0.812', None -> 'undefined'."""
    return "undefined" if value is None else f"{value:.3f}"

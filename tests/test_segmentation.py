"""Tests for the segmentation algorithms, morphology and the pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from core.comparison_engine import compare_algorithms
from core.errors import ParameterError
from core.image_loader import extract_slice, load_source
from core.morphological_processing import MorphologyParams, fill_holes, refine, remove_small
from core.pipeline import CLASSICAL, PipelineConfig, run_analysis
from core.threshold_segmentation import (
    AdaptiveThresholdParams,
    GlobalThresholdParams,
    OtsuParams,
    adaptive_threshold,
    global_threshold,
    otsu_threshold,
)
from core.watershed_segmentation import WatershedParams, watershed_segment
from utils.image_utils import encode_png


def _two_level(low=0.2, high=0.8, size=64):
    img = np.full((size, size), low, dtype=np.float32)
    img[16:48, 16:48] = high
    return img


def test_otsu_threshold_falls_between_the_two_peaks():
    img = _two_level()
    roi = np.ones(img.shape, bool)
    mask, t = otsu_threshold(img, roi)
    assert 0.2 * 255 <= t < 0.8 * 255  # two-level histogram: T sits on the lower level
    assert mask.sum() == 32 * 32


def test_otsu_ignores_pixels_outside_roi():
    img = _two_level()
    img[:, :8] = 0.0  # black border that would pull the threshold down
    roi = np.ones(img.shape, bool)
    roi[:, :8] = False
    mask, t = otsu_threshold(img, roi)
    assert t >= 0.2 * 255  # the zero border would otherwise pull T below 51
    assert not mask[:, :8].any()


def test_global_threshold_polarity():
    img = _two_level()
    roi = np.ones(img.shape, bool)
    bright, _ = global_threshold(img, roi, GlobalThresholdParams(threshold=128, polarity="bright"))
    dark, _ = global_threshold(img, roi, GlobalThresholdParams(threshold=128, polarity="dark"))
    assert bright.sum() == 32 * 32
    assert dark.sum() == 64 * 64 - 32 * 32
    with pytest.raises(ParameterError):
        global_threshold(img, roi, GlobalThresholdParams(polarity="sideways"))


def test_adaptive_threshold_finds_local_bright_spot_on_gradient():
    # A brightness ramp defeats a single global threshold, not a local one.
    ramp = np.tile(np.linspace(0.1, 0.7, 128, dtype=np.float32), (128, 1))
    img = ramp.copy()
    img[60:68, 20:28] += 0.25
    roi = np.ones(img.shape, bool)
    mask, _ = adaptive_threshold(img, roi, AdaptiveThresholdParams(block_size=31, c=-15))
    assert mask[60:68, 20:28].mean() > 0.9
    assert mask.sum() < 200


def test_adaptive_rejects_even_block_size():
    img = _two_level()
    with pytest.raises(ParameterError):
        adaptive_threshold(img, np.ones(img.shape, bool), AdaptiveThresholdParams(block_size=10))


def test_watershed_separates_two_touching_discs(two_touching_discs):
    roi = np.ones(two_touching_discs.shape, bool)
    mask, labels, _ = watershed_segment(two_touching_discs, roi, WatershedParams())
    assert len(np.unique(labels[labels > 0])) == 2
    # Otsu alone sees one connected blob:
    otsu_mask, _ = otsu_threshold(two_touching_discs, roi, OtsuParams())
    from scipy import ndimage as ndi
    assert ndi.label(otsu_mask)[1] == 1


def test_morphology_fill_and_remove_small():
    m = np.zeros((40, 40), bool)
    m[5:25, 5:25] = True
    m[10:15, 10:15] = False  # hole
    m[35, 35] = True  # speck
    assert fill_holes(m)[12, 12]
    assert not remove_small(m, 10)[35, 35]
    roi = np.ones(m.shape, bool)
    roi[:, :10] = False
    out = refine(m, roi, MorphologyParams(open_enabled=False, close_enabled=False))
    assert not out[:, :10].any()


@pytest.mark.parametrize("algorithm", CLASSICAL)
def test_every_algorithm_runs_through_the_pipeline(phantom, algorithm):
    src = load_source("p.png", encode_png(phantom["image"]))
    image = extract_slice(src)
    res = run_analysis(image, PipelineConfig(algorithm=algorithm, timing_repeats=1))
    seg = res.segmentation
    assert seg.refined_mask.dtype == bool and seg.refined_mask.shape == image.shape
    assert seg.timing_ms["total_ms"] >= 0
    assert not (seg.refined_mask & ~res.brain_mask).any()  # never outside the brain
    assert res.evaluation is None  # no ground truth -> no metrics at all


def test_comparison_shares_identical_input_and_omits_metrics_without_truth(phantom):
    src = load_source("p.png", encode_png(phantom["image"]))
    image = extract_slice(src)
    cmp = compare_algorithms(image, PipelineConfig(timing_repeats=1))
    pres = [r.preprocessed for r in cmp.results.values()]
    assert all(p is pres[0] for p in pres)
    assert "Dice" not in cmp.summary.columns
    with_truth = compare_algorithms(image, PipelineConfig(timing_repeats=1), truth=phantom["lesion"])
    assert "Dice" in with_truth.summary.columns


def test_config_round_trip():
    cfg = PipelineConfig(algorithm="adaptive", algorithm_params=AdaptiveThresholdParams(block_size=21))
    again = PipelineConfig.from_dict(cfg.to_dict())
    assert again.to_dict() == cfg.to_dict()

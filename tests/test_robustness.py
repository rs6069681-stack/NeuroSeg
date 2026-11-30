"""
Robustness tests: unusual file types and random parameter combinations.

The goal is that every input either works or raises a NeuroSegError with a
readable message; nothing may crash with an unexpected exception.
"""

from __future__ import annotations

import random
from dataclasses import replace

import cv2
import numpy as np
import pytest

from core.brain_mask import BrainMaskParams, head_coverage, extract_brain_mask
from core.errors import NeuroSegError
from core.image_loader import extract_slice, load_source
from core.models import SliceSelection
from core.morphological_processing import MorphologyParams
from core.pipeline import CLASSICAL, PipelineConfig, run_analysis
from core.preprocessing_engine import PreprocessParams
from core.region_analysis import RegionFilterParams
from core.threshold_segmentation import AdaptiveThresholdParams, GlobalThresholdParams, OtsuParams
from core.watershed_segmentation import WatershedParams
from utils.image_utils import to_uint8


def _enc(img, ext):
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("kind", ["png16", "rgba", "jpg_gray", "tiff16", "tiff_multipage16"])
def test_unusual_encodings_load_and_run(phantom, kind):
    img = phantom["image"]
    if kind == "png16":
        name, raw = "a.png", _enc((img * 65535).astype(np.uint16), ".png")
    elif kind == "rgba":
        u8 = to_uint8(img)
        name, raw = "a.png", _enc(np.dstack([u8, u8, u8, np.full_like(u8, 255)]), ".png")
    elif kind == "jpg_gray":
        name, raw = "a.jpg", _enc(to_uint8(img), ".jpg")
    elif kind == "tiff16":
        name, raw = "a.tif", _enc((img * 4000).astype(np.uint16), ".tif")
    else:
        pages = [(img * 4000).astype(np.uint16)] * 3
        ok, buf = cv2.imencodemulti(".tif", pages)
        assert ok
        name, raw = "a.tif", buf.tobytes()
    src = load_source(name, raw)
    sel = SliceSelection(axis=2, index=1) if src.is_volume else SliceSelection()
    image = extract_slice(src, sel)
    assert image.pixels.dtype == np.float32 and image.pixels.max() <= 1.0
    res = run_analysis(image, PipelineConfig(timing_repeats=1))
    assert res.segmentation.refined_mask.shape == image.shape


def test_tiny_image_gives_clear_error_or_result():
    img = np.zeros((6, 6), np.uint8)
    img[2:4, 2:4] = 200
    image = extract_slice(load_source("t.png", _enc(img, ".png")))
    for algo in CLASSICAL:
        try:
            run_analysis(image, replace(PipelineConfig(timing_repeats=1), algorithm=algo))
        except NeuroSegError as exc:
            assert str(exc)  # a readable message


def _random_config(rng: random.Random, algo: str) -> PipelineConfig:
    odd = lambda lo, hi: rng.randrange(lo, hi + 1, 2)  # noqa: E731
    params = {
        "global": GlobalThresholdParams(threshold=rng.randint(0, 255), polarity=rng.choice(["bright", "dark"])),
        "otsu": OtsuParams(polarity=rng.choice(["bright", "dark"])),
        "adaptive": AdaptiveThresholdParams(method=rng.choice(["mean", "gaussian"]), block_size=odd(3, 151),
                                            c=float(rng.randint(-50, 50)), polarity=rng.choice(["bright", "dark"])),
        "watershed": WatershedParams(polarity=rng.choice(["bright", "dark"]), fg_fraction=rng.uniform(0.1, 0.9),
                                     bg_dilate_radius=rng.randint(1, 15)),
    }[algo]
    return PipelineConfig(
        preprocess=PreprocessParams(
            median_enabled=rng.random() < 0.5, median_ksize=rng.choice([3, 5, 7]),
            gaussian_enabled=rng.random() < 0.5, gaussian_ksize=odd(3, 11), gaussian_sigma=rng.uniform(0.1, 5),
            stretch_enabled=rng.random() < 0.5, stretch_low_pct=rng.uniform(0, 20), stretch_high_pct=rng.uniform(80, 100),
            clahe_enabled=rng.random() < 0.5, clahe_clip_limit=rng.uniform(0.5, 8), clahe_tile_grid=rng.randint(2, 16),
            normalize_enabled=rng.random() < 0.5),
        brain_mask_enabled=rng.random() < 0.5,
        brain_mask=BrainMaskParams(smooth_sigma=rng.uniform(0, 5), erode_radius=rng.randint(0, 15)),
        algorithm=algo,
        algorithm_params=params,
        morphology=MorphologyParams(
            open_enabled=rng.random() < 0.5, open_radius=rng.randint(1, 10),
            close_enabled=rng.random() < 0.5, close_radius=rng.randint(1, 10),
            fill_enabled=rng.random() < 0.5, remove_small_enabled=rng.random() < 0.5,
            min_area_px=rng.randint(1, 5000)),
        region_filter=RegionFilterParams(min_area_px=rng.randint(1, 5000),
                                         max_brain_fraction=rng.uniform(0.05, 1.0),
                                         rank_by=rng.choice(["area", "contrast"])),
        timing_repeats=1,
    )


def test_random_parameter_combinations_never_crash(phantom):
    """120 random settings within the ranges the interface allows."""
    image = extract_slice(load_source("p.png", _enc(to_uint8(phantom["image"]), ".png")))
    rng = random.Random(42)
    for i in range(120):
        algo = CLASSICAL[i % 4]
        cfg = _random_config(rng, algo)
        try:
            res = run_analysis(image, cfg, truth=phantom["lesion"])
        except NeuroSegError:
            continue  # expected, user-facing message
        assert res.segmentation.refined_mask.dtype == bool
        assert not (res.segmentation.refined_mask & ~res.brain_mask).any()


def test_head_coverage_flags_skull_kept(phantom):
    brain = extract_brain_mask(phantom["image"])
    assert head_coverage(phantom["image"], brain) < 0.9  # skull correctly removed
    whole_head = np.ones_like(brain)
    assert head_coverage(phantom["image"], whole_head) > 0.97

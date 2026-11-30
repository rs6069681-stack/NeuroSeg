"""Tests for core/preprocessing_engine.py and core/brain_mask.py."""

from __future__ import annotations

import numpy as np
import pytest

from core.brain_mask import BrainMaskParams, extract_brain_mask, foreground_mask
from core.errors import BrainMaskError, ParameterError
from core.preprocessing_engine import (
    PreprocessParams,
    clahe,
    contrast_stretch,
    gaussian_filter,
    median_filter,
    normalize,
    run_preprocessing,
)


def test_outputs_are_float32_in_range_and_keep_shape(phantom):
    img = phantom["image"]
    for out in (
        median_filter(img, 5),
        gaussian_filter(img, 5, 1.0),
        contrast_stretch(img, 1, 99),
        clahe(img, 2.0, 8),
        normalize(img),
    ):
        assert out.dtype == np.float32
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_input_is_not_modified(phantom):
    img = phantom["image"]
    before = img.copy()
    run_preprocessing(img, PreprocessParams(stretch_enabled=True))
    assert np.array_equal(img, before)


def test_median_removes_salt_and_pepper():
    img = np.full((50, 50), 0.5, dtype=np.float32)
    rng = np.random.default_rng(0)
    idx = rng.choice(img.size, 100, replace=False)
    noisy = img.copy().ravel()
    noisy[idx[:50]] = 1.0
    noisy[idx[50:]] = 0.0
    noisy = noisy.reshape(img.shape)
    out = median_filter(noisy, 3)
    assert np.abs(out - 0.5).max() < 0.01


def test_gaussian_reduces_noise_variance():
    rng = np.random.default_rng(1)
    noisy = np.clip(0.5 + rng.normal(0, 0.1, (100, 100)), 0, 1).astype(np.float32)
    assert gaussian_filter(noisy, 5, 1.5).std() < noisy.std() / 2


def test_invalid_kernel_sizes_raise():
    img = np.zeros((10, 10), np.float32)
    with pytest.raises(ParameterError):
        median_filter(img, 4)
    with pytest.raises(ParameterError):
        gaussian_filter(img, 2, 1.0)


def test_steps_report_only_enabled_operations(phantom):
    _, steps = run_preprocessing(
        phantom["image"],
        PreprocessParams(median_enabled=False, gaussian_enabled=True, clahe_enabled=False, normalize_enabled=False),
    )
    assert len(steps) == 1 and steps[0].startswith("Gaussian")


def test_brain_mask_removes_skull_ring(phantom):
    mask = extract_brain_mask(phantom["image"])
    truth = phantom["brain"]
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.95
    # No skull pixels (radius >= 108) may be inside the mask.
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    r = np.hypot(yy - 128, xx - 128)
    assert not mask[r >= 108].any()


def test_brain_mask_rejects_implausibly_small_result():
    img = np.zeros((100, 100), np.float32)
    img[50, 50] = 1.0  # a single bright pixel is not a brain
    with pytest.raises(BrainMaskError):
        extract_brain_mask(img, BrainMaskParams(erode_radius=0))


def test_foreground_mask_for_skull_stripped_image(stripped_phantom):
    fg = foreground_mask(stripped_phantom["image"])
    truth = stripped_phantom["brain"]
    assert (fg & truth).sum() / (fg | truth).sum() > 0.97

"""Tests for the optional AI (U-Net) algorithm. Network tests skip without PyTorch or weights."""

import numpy as np
import pytest

import config
from core import unet_segmentation as u
from core.errors import ParameterError
from core.models import ImageSource, SliceSelection, WorkingImage
from core.pipeline import ALGORITHMS, CLASSICAL, PipelineConfig, available_algorithms, run_analysis


def _rgb_image(h=200, w=180):
    rng = np.random.default_rng(0)
    data = (rng.random((h, w, 3)) * 60).astype(np.uint8)
    data[60:110, 70:120, 1] = 220  # bright blob in the "FLAIR" channel
    src = ImageSource("x.tif", "0" * 64, "tiff", data, False, 3, None)
    return WorkingImage(data[:, :, 1].astype(np.float32) / 255.0, src, SliceSelection(channel=1), None)


def test_registry_keeps_four_classical_and_one_ai():
    assert CLASSICAL == ["global", "adaptive", "otsu", "watershed"]
    assert ALGORITHMS["unet"].kind == "ai" and ALGORITHMS["unet"].needs_image
    assert set(CLASSICAL) <= set(available_algorithms())


def test_params_are_validated():
    with pytest.raises(ParameterError):
        u.UNetParams(threshold=1.5)
    with pytest.raises(ParameterError):
        u.UNetParams(channel_order="hsv")


def test_missing_weights_give_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.delenv("NEUROSEG_UNET_MODEL", raising=False)
    assert u.model_path() is None
    ok, why = u.availability()
    assert not ok and why
    with pytest.raises(u.ModelUnavailableError):
        run_analysis(_rgb_image(), PipelineConfig(algorithm="unet", brain_mask_enabled=False, timing_repeats=1))


def test_model_input_uses_all_file_channels_or_repeats_gray():
    img = _rgb_image()
    rgb, how = u.model_input(img)
    assert rgb.shape == (200, 180, 3) and np.array_equal(rgb, img.source.data) and "three channels" in how
    gray_src = ImageSource("g.png", "0" * 64, "png", img.source.data[:, :, 1], False, 1, None)
    gray = WorkingImage(img.pixels, gray_src, SliceSelection(), None)
    rgb2, how2 = u.model_input(gray)
    assert np.array_equal(rgb2[:, :, 0], rgb2[:, :, 2]) and "copied" in how2


@pytest.mark.skipif(not u.is_available(), reason="PyTorch or the U-Net weights are not installed")
def test_unet_runs_through_the_pipeline_on_cpu():
    res = run_analysis(_rgb_image(), PipelineConfig(algorithm="unet", brain_mask_enabled=False, timing_repeats=1))
    seg = res.segmentation
    assert seg.algorithm == "unet" and seg.raw_mask.shape == (200, 180) and seg.raw_mask.dtype == bool
    prob = u.predict_probability(u.model_input(_rgb_image())[0])
    assert prob.shape == (200, 180) and 0.0 <= prob.min() <= prob.max() <= 1.0

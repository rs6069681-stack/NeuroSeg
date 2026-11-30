"""
Stage 2 - preprocessing (denoise, then enhance).

Every function takes and returns a float32 image in [0, 1] and never modifies
its input. run_preprocessing() applies the enabled steps in a fixed order:

    median -> Gaussian -> contrast stretch -> CLAHE -> normalise

Denoising comes first because CLAHE amplifies whatever noise is left.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config
from utils.image_utils import to_float, to_uint8
from utils.validation import validate_odd, validate_range

_D = config.DEFAULTS["preprocess"]


@dataclass(frozen=True)
class PreprocessParams:
    median_enabled: bool = _D["median_enabled"]
    median_ksize: int = _D["median_ksize"]
    gaussian_enabled: bool = _D["gaussian_enabled"]
    gaussian_ksize: int = _D["gaussian_ksize"]
    gaussian_sigma: float = _D["gaussian_sigma"]
    stretch_enabled: bool = _D["stretch_enabled"]
    stretch_low_pct: float = _D["stretch_low_pct"]
    stretch_high_pct: float = _D["stretch_high_pct"]
    clahe_enabled: bool = _D["clahe_enabled"]
    clahe_clip_limit: float = _D["clahe_clip_limit"]
    clahe_tile_grid: int = _D["clahe_tile_grid"]
    normalize_enabled: bool = _D["normalize_enabled"]


def median_filter(img: np.ndarray, ksize: int) -> np.ndarray:
    """
    Median filter: replaces each pixel by the median of its ksize x ksize
    neighbourhood. Removes salt-and-pepper noise while keeping edges sharp.
    """
    ksize = validate_odd(ksize, "Median kernel size")
    validate_range(ksize, "Median kernel size", 3, 7)
    return to_float(cv2.medianBlur(to_uint8(img), ksize))


def gaussian_filter(img: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """
    Gaussian filter: weighted average with weights
    G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)). Suppresses Gaussian-like noise.
    Runs in float32, so no precision is lost to 8-bit rounding.
    """
    ksize = validate_odd(ksize, "Gaussian kernel size")
    validate_range(sigma, "Gaussian sigma", 0.1, 10.0)
    out = cv2.GaussianBlur(img.astype(np.float32), (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def contrast_stretch(img: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    """Linear stretch so the low/high percentiles map to 0 and 1."""
    validate_range(low_pct, "Lower percentile", 0.0, 49.0)
    validate_range(high_pct, "Upper percentile", 51.0, 100.0)
    lo, hi = np.percentile(img, [low_pct, high_pct])
    if hi <= lo:
        return img.astype(np.float32).copy()
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def clahe(img: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalisation).

    The image is split into tile_grid x tile_grid tiles; each tile's histogram
    is equalised, but histogram bins are clipped at `clip_limit` first so that
    noise in flat areas is not over-amplified. Tiles are blended bilinearly.
    """
    validate_range(clip_limit, "CLAHE clip limit", 0.5, 10.0)
    validate_range(tile_grid, "CLAHE tile grid", 2, 32)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return to_float(op.apply(to_uint8(img)))


def normalize(img: np.ndarray) -> np.ndarray:
    """Min-max normalisation to [0, 1]."""
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def run_preprocessing(img: np.ndarray, p: PreprocessParams | None = None) -> tuple[np.ndarray, list[str]]:
    """Apply the enabled steps in fixed order. Returns (image, steps applied)."""
    p = p or PreprocessParams()
    out = img.astype(np.float32).copy()
    steps: list[str] = []
    if p.median_enabled:
        out = median_filter(out, p.median_ksize)
        steps.append(f"Median filter (kernel {p.median_ksize})")
    if p.gaussian_enabled:
        out = gaussian_filter(out, p.gaussian_ksize, p.gaussian_sigma)
        steps.append(f"Gaussian filter (kernel {p.gaussian_ksize}, sigma {p.gaussian_sigma})")
    if p.stretch_enabled:
        out = contrast_stretch(out, p.stretch_low_pct, p.stretch_high_pct)
        steps.append(f"Contrast stretch ({p.stretch_low_pct}-{p.stretch_high_pct} percentile)")
    if p.clahe_enabled:
        out = clahe(out, p.clahe_clip_limit, p.clahe_tile_grid)
        steps.append(f"CLAHE (clip {p.clahe_clip_limit}, grid {p.clahe_tile_grid}x{p.clahe_tile_grid})")
    if p.normalize_enabled:
        out = normalize(out)
        steps.append("Min-max normalisation")
    return out, steps

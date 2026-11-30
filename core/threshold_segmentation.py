"""
Stage 4 - three threshold-based segmentation methods.

All functions take the preprocessed float32 image and a boolean region of
interest (normally the brain mask) and return (raw_mask, threshold_used).
Thresholds are reported on the 0-255 scale so they are easy to read.

Target polarity:
    "bright" - candidates are brighter than their surroundings
               (typical for lesions on FLAIR, T2, contrast-enhanced T1)
    "dark"   - candidates are darker (often the case on plain T1)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.filters import threshold_otsu

import config
from core.errors import ParameterError
from utils.image_utils import to_uint8
from utils.validation import validate_odd, validate_range

POLARITIES = ("bright", "dark")


@dataclass(frozen=True)
class GlobalThresholdParams:
    threshold: int = config.DEFAULTS["global"]["threshold"]
    polarity: str = config.DEFAULTS["global"]["polarity"]


@dataclass(frozen=True)
class OtsuParams:
    polarity: str = config.DEFAULTS["otsu"]["polarity"]


@dataclass(frozen=True)
class AdaptiveThresholdParams:
    method: str = config.DEFAULTS["adaptive"]["method"]  # "mean" | "gaussian"
    block_size: int = config.DEFAULTS["adaptive"]["block_size"]
    c: float = config.DEFAULTS["adaptive"]["c"]
    polarity: str = config.DEFAULTS["adaptive"]["polarity"]


def _check_polarity(polarity: str) -> None:
    if polarity not in POLARITIES:
        raise ParameterError(f"Polarity must be 'bright' or 'dark' (got '{polarity}').")


def _check_roi(img: np.ndarray, roi: np.ndarray) -> None:
    if roi.shape != img.shape:
        raise ParameterError("The region of interest must have the same shape as the image.")
    if not roi.any():
        raise ParameterError("The region of interest is empty, so there is nothing to segment.")


def global_threshold(
    img: np.ndarray, roi: np.ndarray, p: GlobalThresholdParams | None = None
) -> tuple[np.ndarray, float]:
    """
    Global (fixed) threshold: one value T for the whole image.
        bright: foreground = I(x, y) > T
        dark:   foreground = I(x, y) < T
    """
    p = p or GlobalThresholdParams()
    _check_polarity(p.polarity)
    _check_roi(img, roi)
    validate_range(p.threshold, "Threshold", 0, 255)
    u8 = to_uint8(img)
    mask = u8 > p.threshold if p.polarity == "bright" else u8 < p.threshold
    return mask & roi, float(p.threshold)


def otsu_threshold(
    img: np.ndarray, roi: np.ndarray, p: OtsuParams | None = None
) -> tuple[np.ndarray, float]:
    """
    Otsu's method: choose T that maximises the between-class variance
        sigma_B^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2
    The histogram is built only from pixels inside `roi`, so the large black
    background outside the head does not pull the threshold down.
    """
    p = p or OtsuParams()
    _check_polarity(p.polarity)
    _check_roi(img, roi)
    u8 = to_uint8(img)
    values = u8[roi]
    if values.min() == values.max():
        raise ParameterError("All pixels inside the region of interest have the same value.")
    t = float(threshold_otsu(values))
    mask = u8 > t if p.polarity == "bright" else u8 <= t
    return mask & roi, t


def _fill_outside(u8: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """
    Replace pixels outside the ROI by the ROI's mean value. Without this the
    black background lowers the local mean near the brain edge, and adaptive
    thresholding marks a false bright rim all around the brain.
    """
    out = u8.copy()
    out[~roi] = int(round(float(u8[roi].mean())))
    return out


def adaptive_threshold(
    img: np.ndarray, roi: np.ndarray, p: AdaptiveThresholdParams | None = None
) -> tuple[np.ndarray, None]:
    """
    Adaptive (local) threshold: each pixel gets its own threshold
        T(x, y) = mean of the block_size x block_size neighbourhood - C
    ("gaussian" uses a Gaussian-weighted mean). A negative C therefore asks
    for pixels clearly brighter than their neighbourhood.
    """
    p = p or AdaptiveThresholdParams()
    _check_polarity(p.polarity)
    _check_roi(img, roi)
    block = validate_odd(p.block_size, "Block size")
    if p.method not in ("mean", "gaussian"):
        raise ParameterError("Adaptive method must be 'mean' or 'gaussian'.")
    validate_range(p.c, "Constant C", -100, 100)

    u8 = to_uint8(img if p.polarity == "bright" else 1.0 - img)
    u8 = _fill_outside(u8, roi)
    method = cv2.ADAPTIVE_THRESH_MEAN_C if p.method == "mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    out = cv2.adaptiveThreshold(u8, 255, method, cv2.THRESH_BINARY, block, float(p.c))
    return (out > 0) & roi, None

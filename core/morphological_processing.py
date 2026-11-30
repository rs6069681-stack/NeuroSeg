"""
Stage 5 - morphological refinement of a binary mask.

    opening  = erosion then dilation  -> removes specks and thin spurs
    closing  = dilation then erosion  -> bridges small gaps, smooths outlines
    hole fill                          -> makes regions solid
    small-object removal               -> drops components below a minimum area

refine() applies the enabled operations in that order and finally restricts
the result to the region of interest (the brain mask).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

import config
from utils.image_utils import disk
from utils.validation import validate_range

_D = config.DEFAULTS["morphology"]
_EIGHT = np.ones((3, 3), dtype=bool)  # 8-connectivity


@dataclass(frozen=True)
class MorphologyParams:
    open_enabled: bool = _D["open_enabled"]
    open_radius: int = _D["open_radius"]
    close_enabled: bool = _D["close_enabled"]
    close_radius: int = _D["close_radius"]
    fill_enabled: bool = _D["fill_enabled"]
    remove_small_enabled: bool = _D["remove_small_enabled"]
    min_area_px: int = _D["min_area_px"]


def open_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    validate_range(radius, "Opening radius", 0, 30)
    if radius == 0:
        return mask.astype(bool).copy()
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(radius)).astype(bool)


def close_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    validate_range(radius, "Closing radius", 0, 30)
    if radius == 0:
        return mask.astype(bool).copy()
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(radius)).astype(bool)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_fill_holes(mask.astype(bool))


def remove_small(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Remove 8-connected components smaller than min_area_px pixels."""
    validate_range(min_area_px, "Minimum area", 0, 10**7)
    labels, n = ndi.label(mask.astype(bool), structure=_EIGHT)
    if n == 0 or min_area_px <= 1:
        return mask.astype(bool).copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area_px
    keep[0] = False
    return keep[labels]


def refine(mask: np.ndarray, roi: np.ndarray, p: MorphologyParams | None = None) -> np.ndarray:
    """Apply the enabled operations in fixed order, then AND with the ROI."""
    p = p or MorphologyParams()
    out = mask.astype(bool)
    if p.open_enabled:
        out = open_mask(out, p.open_radius)
    if p.close_enabled:
        out = close_mask(out, p.close_radius)
    if p.fill_enabled:
        out = fill_holes(out)
    out &= roi
    if p.remove_small_enabled:
        out = remove_small(out, p.min_area_px)
    return out

"""
Stage 3 - brain extraction (classical skull removal).

In T1, T2 and FLAIR slices the scalp and skull can be as bright as a lesion,
so without this step every threshold method reports the skull ring as its
largest "candidate". The method uses only thresholding and morphology:

    1. Gaussian smoothing           - suppress noise before thresholding
    2. Otsu threshold               - separate head from air background
    3. Erosion                      - cut thin bridges between brain and skull
    4. Largest connected component  - keep the brain, drop the skull ring
    5. Hole filling                 - include dark ventricles / lesions inside
    6. Dilation                     - restore the size lost in step 3

Images that are already skull-stripped (e.g. BraTS) can skip this stage; the
pipeline then uses full_mask(), or the non-zero area of the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

import config
from core.errors import BrainMaskError
from utils.image_utils import disk, to_uint8
from utils.validation import validate_range

_D = config.DEFAULTS["brain_mask"]


@dataclass(frozen=True)
class BrainMaskParams:
    smooth_sigma: float = _D["smooth_sigma"]
    erode_radius: int = _D["erode_radius"]
    min_fraction: float = _D["min_fraction"]


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected component of a boolean mask."""
    labels, n = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # ignore background
    return labels == int(np.argmax(sizes))


def extract_brain_mask(img: np.ndarray, p: BrainMaskParams | None = None) -> np.ndarray:
    """Return a boolean brain mask for a float32 [0, 1] image."""
    p = p or BrainMaskParams()
    validate_range(p.smooth_sigma, "Smoothing sigma", 0.0, 10.0)
    validate_range(p.erode_radius, "Erosion radius", 0, 30)

    smooth = img.astype(np.float32)
    if p.smooth_sigma > 0:
        smooth = cv2.GaussianBlur(smooth, (0, 0), sigmaX=p.smooth_sigma)

    # Step 2: Otsu separates head tissue from the dark background.
    t, _ = cv2.threshold(to_uint8(smooth), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    head = to_uint8(smooth) > t

    # Steps 3-6.
    kernel = disk(p.erode_radius)
    eroded = cv2.erode(head.astype(np.uint8), kernel).astype(bool) if p.erode_radius > 0 else head
    brain = largest_component(eroded)
    brain = ndi.binary_fill_holes(brain)
    if p.erode_radius > 0:
        brain = cv2.dilate(brain.astype(np.uint8), kernel).astype(bool)
        brain &= ndi.binary_fill_holes(head)  # never grow outside the head
    brain = ndi.binary_fill_holes(brain)

    fraction = float(brain.mean())
    if fraction < p.min_fraction:
        raise BrainMaskError(
            f"Brain extraction kept only {fraction:.1%} of the image, which is too small to be a brain. "
            "Try a smaller erosion radius, or switch brain extraction off if the image is already "
            "skull-stripped."
        )
    return brain


def full_mask(shape: tuple[int, int]) -> np.ndarray:
    """All-True mask, used when brain extraction is switched off."""
    return np.ones(shape, dtype=bool)


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """
    Non-zero area of an image whose background is exactly 0 (typical for
    skull-stripped datasets). Falls back to the full image if nothing is zero.
    """
    fg = ndi.binary_fill_holes(img > 0)
    return fg if fg.any() and not fg.all() else full_mask(img.shape)


def head_coverage(img: np.ndarray, brain: np.ndarray) -> float:
    """
    Fraction of the whole head (all non-background tissue, holes filled) that
    the brain mask covers. Values close to 1.0 on an image that still has its
    skull suggest that brain extraction kept the skull; the UI then asks the
    user to check the mask. Used only as a warning, never to change results.
    """
    fg = img > max(0.05, float(img.min()))
    head = ndi.binary_fill_holes(largest_component(fg))
    area = int(head.sum())
    return float((brain & head).sum()) / area if area else 0.0

"""
Stage 4 - marker-controlled watershed.

The watershed transform treats the gradient image as a landscape and floods
it from marker points; basins meet along ridges of high gradient, which are
the object boundaries. Plain watershed over-segments badly, so markers are
built first:

    1. Coarse foreground   - Otsu threshold inside the ROI (polarity applied),
                             cleaned with a small opening
    2. Sure background     - everything outside a dilation of the foreground
    3. Distance transform  - distance of each foreground pixel to background
    4. Sure foreground     - pixels whose distance exceeds fg_fraction of the
                             maximum distance *within their own component*
                             (so small regions are not lost next to big ones)
    5. Markers             - each sure-foreground blob gets its own label;
                             sure background gets label 1
    6. Watershed           - flood the Sobel gradient from the markers
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.segmentation import watershed

import config
from core.threshold_segmentation import OtsuParams, otsu_threshold
from utils.image_utils import disk
from utils.validation import validate_range

_D = config.DEFAULTS["watershed"]


@dataclass(frozen=True)
class WatershedParams:
    polarity: str = _D["polarity"]
    fg_fraction: float = _D["fg_fraction"]
    bg_dilate_radius: int = _D["bg_dilate_radius"]


def watershed_segment(
    img: np.ndarray, roi: np.ndarray, p: WatershedParams | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (mask, basin_labels, coarse_threshold). Labels start at 1."""
    p = p or WatershedParams()
    validate_range(p.fg_fraction, "Sure-foreground fraction", 0.05, 0.95)
    validate_range(p.bg_dilate_radius, "Background dilation radius", 1, 30)

    # 1. Coarse foreground from Otsu, cleaned with a small opening.
    coarse, t = otsu_threshold(img, roi, OtsuParams(polarity=p.polarity))
    coarse = cv2.morphologyEx(coarse.astype(np.uint8), cv2.MORPH_OPEN, disk(1)).astype(bool)
    if not coarse.any():
        empty = np.zeros(img.shape, dtype=bool)
        return empty, np.zeros(img.shape, dtype=np.int32), t

    # 2. Sure background: outside a dilated foreground (or outside the ROI).
    sure_bg = ~cv2.dilate(coarse.astype(np.uint8), disk(p.bg_dilate_radius)).astype(bool) | ~roi

    # 3-4. Distance transform and per-component sure foreground.
    dist = ndi.distance_transform_edt(coarse)
    comp, n = ndi.label(coarse, structure=np.ones((3, 3), dtype=bool))
    comp_max = np.zeros(n + 1, dtype=np.float64)
    comp_max[1:] = ndi.maximum(dist, labels=comp, index=np.arange(1, n + 1))
    sure_fg = (dist > p.fg_fraction * comp_max[comp]) & (comp > 0)

    # 5. Markers: 1 = background, 2..k+1 = foreground seeds, 0 = unknown.
    seeds, k = ndi.label(sure_fg, structure=np.ones((3, 3), dtype=bool))
    markers = np.zeros(img.shape, dtype=np.int32)
    markers[sure_bg] = 1
    markers[seeds > 0] = seeds[seeds > 0] + 1

    # 6. Flood the gradient magnitude. Ridges of high gradient = boundaries.
    gradient = sobel(img.astype(np.float64))
    basins = watershed(gradient, markers, mask=roi)

    labels = np.where(basins > 1, basins - 1, 0).astype(np.int32)
    return labels > 0, labels, t

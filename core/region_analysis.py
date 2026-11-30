"""
Stage 6 - contour detection and region measurement.

Each connected component of the refined mask is a *candidate region*. For
every region we compute size, position and shape descriptors:

    area A           number of pixels
    perimeter P      length of the traced outer contour (cv2.arcLength)
    circularity      4 * pi * A / P^2      (1 for a perfect disc)
    solidity         A / area of convex hull
    eccentricity     of the ellipse with the same second moments (0 = circle)
    extent           A / bounding-box area
    contrast         mean intensity inside minus mean of a 5-pixel ring around
                     the region (inside the brain mask)

Regions are ranked by area or contrast. Nothing here labels a region as a
tumour: the output is a list of measured candidates for a human to review.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops

import config
from core.errors import ParameterError
from core.models import RegionStats
from utils.image_utils import disk

_D = config.DEFAULTS["region_filter"]
_RING_PX = 5


@dataclass(frozen=True)
class RegionFilterParams:
    min_area_px: int = _D["min_area_px"]
    max_brain_fraction: float = _D["max_brain_fraction"]
    rank_by: str = _D["rank_by"]  # "area" | "contrast"


def label_regions(mask: np.ndarray) -> np.ndarray:
    """8-connected component labelling. 0 = background."""
    labels, _ = ndi.label(mask.astype(bool), structure=np.ones((3, 3), dtype=bool))
    return labels.astype(np.int32)


def _outer_contour(region_mask: np.ndarray, offset_xy: tuple[int, int]) -> np.ndarray:
    """Longest external contour of a cropped region, in full-image x, y."""
    contours, _ = cv2.findContours(
        region_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return np.zeros((0, 2), dtype=np.int32)
    c = max(contours, key=len).reshape(-1, 2)
    return (c + np.array(offset_xy)).astype(np.int32)


def measure_regions(
    labels: np.ndarray,
    intensity: np.ndarray,
    roi: np.ndarray | None = None,
    spacing_mm: tuple[float, float] | None = None,
) -> list[RegionStats]:
    """Measure every labelled region. `intensity` is the working image (0..1)."""
    if labels.shape != intensity.shape:
        raise ParameterError("Label image and intensity image must have the same shape.")
    roi = np.ones(labels.shape, dtype=bool) if roi is None else roi
    h, w = labels.shape
    pad = _RING_PX + 1
    ring_kernel = disk(_RING_PX)
    results: list[RegionStats] = []

    for rp in regionprops(labels, intensity_image=intensity):
        r0, c0, r1, c1 = rp.bbox  # rows/cols, end exclusive
        # Work on a padded crop around the region: much faster than full image.
        y0, x0 = max(r0 - pad, 0), max(c0 - pad, 0)
        y1, x1 = min(r1 + pad, h), min(c1 + pad, w)
        crop = labels[y0:y1, x0:x1] == rp.label

        contour = _outer_contour(crop, (x0, y0))
        perimeter = float(cv2.arcLength(contour.reshape(-1, 1, 2), True)) if len(contour) > 1 else 0.0
        area = int(rp.area)
        # Circularity is unreliable for tiny regions (pixel grid); cap at 1.
        circularity = min(4.0 * np.pi * area / perimeter**2, 1.0) if perimeter > 0 else 0.0

        ring = cv2.dilate(crop.astype(np.uint8), ring_kernel).astype(bool) & ~crop
        ring &= roi[y0:y1, x0:x1]
        ring &= labels[y0:y1, x0:x1] == 0  # do not count neighbouring regions
        inside_mean = float(rp.intensity_mean)
        ring_vals = intensity[y0:y1, x0:x1][ring]
        contrast = inside_mean - float(ring_vals.mean()) if ring_vals.size else 0.0

        cy, cx = rp.centroid
        area_mm2 = area * spacing_mm[0] * spacing_mm[1] if spacing_mm else None
        results.append(
            RegionStats(
                label=int(rp.label),
                area_px=area,
                perimeter_px=round(perimeter, 2),
                centroid_xy=(round(float(cx), 2), round(float(cy), 2)),
                bbox_xywh=(int(c0), int(r0), int(c1 - c0), int(r1 - r0)),
                circularity=round(float(circularity), 4),
                solidity=round(float(rp.solidity), 4),
                eccentricity=round(float(rp.eccentricity), 4),
                extent=round(float(rp.extent), 4),
                mean_intensity=round(inside_mean, 4),
                contrast=round(contrast, 4),
                area_mm2=round(area_mm2, 2) if area_mm2 is not None else None,
                contour=contour,
            )
        )
    return results


def filter_and_rank(
    regions: list[RegionStats],
    p: RegionFilterParams | None = None,
    brain_area_px: int | None = None,
) -> list[RegionStats]:
    """
    Drop regions below the minimum area or larger than max_brain_fraction of
    the brain (such regions are almost always whole-tissue classes, not focal
    candidates), then sort by area or contrast, largest first.
    """
    p = p or RegionFilterParams()
    if p.rank_by not in ("area", "contrast"):
        raise ParameterError("Ranking must be by 'area' or 'contrast'.")
    kept = [r for r in regions if r.area_px >= p.min_area_px]
    if brain_area_px:
        kept = [r for r in kept if r.area_px <= p.max_brain_fraction * brain_area_px]
    key = (lambda r: r.area_px) if p.rank_by == "area" else (lambda r: r.contrast)
    return sorted(kept, key=key, reverse=True)


def relabel_by_rank(labels: np.ndarray, ranked: list[RegionStats]) -> tuple[np.ndarray, list[RegionStats]]:
    """
    Renumber regions 1..N in rank order and drop filtered-out regions from the
    label image, so the numbers in the table match the numbers on the image.
    """
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    renamed: list[RegionStats] = []
    for new_label, region in enumerate(ranked, start=1):
        lut[region.label] = new_label
        renamed.append(replace(region, label=new_label))
    return lut[labels], renamed


def regions_to_table(regions: list[RegionStats]) -> pd.DataFrame:
    """Tabular view for display and CSV export (contour points omitted)."""
    rows = []
    for r in regions:
        row = {
            "Region": r.label,
            "Area (px)": r.area_px,
            "Perimeter (px)": r.perimeter_px,
            "Centroid x": r.centroid_xy[0],
            "Centroid y": r.centroid_xy[1],
            "BBox x": r.bbox_xywh[0],
            "BBox y": r.bbox_xywh[1],
            "BBox w": r.bbox_xywh[2],
            "BBox h": r.bbox_xywh[3],
            "Circularity": r.circularity,
            "Solidity": r.solidity,
            "Eccentricity": r.eccentricity,
            "Extent": r.extent,
            "Mean intensity": r.mean_intensity,
            "Contrast": r.contrast,
        }
        if r.area_mm2 is not None:
            row["Area (mm²)"] = r.area_mm2
        rows.append(row)
    return pd.DataFrame(rows)

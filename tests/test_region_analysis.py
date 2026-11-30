"""Tests for core/region_analysis.py."""

from __future__ import annotations

import numpy as np

from core.region_analysis import (
    RegionFilterParams,
    filter_and_rank,
    label_regions,
    measure_regions,
    regions_to_table,
    relabel_by_rank,
)


def test_disc_area_and_circularity():
    yy, xx = np.mgrid[:200, :200]
    r = 40
    mask = np.hypot(yy - 100, xx - 100) < r
    labels = label_regions(mask)
    (reg,) = measure_regions(labels, mask.astype(np.float32))
    assert abs(reg.area_px - np.pi * r**2) / (np.pi * r**2) < 0.02
    assert reg.circularity > 0.85
    assert reg.eccentricity < 0.1
    assert abs(reg.centroid_xy[0] - 100) < 0.5 and abs(reg.centroid_xy[1] - 100) < 0.5


def test_square_centroid_bbox_extent_exact():
    mask = np.zeros((50, 60), bool)
    mask[10:20, 30:40] = True  # rows 10-19, cols 30-39
    (reg,) = measure_regions(label_regions(mask), mask.astype(np.float32))
    assert reg.area_px == 100
    assert reg.bbox_xywh == (30, 10, 10, 10)
    assert reg.centroid_xy == (34.5, 14.5)
    assert reg.extent == 1.0 and reg.solidity == 1.0
    assert reg.area_mm2 is None  # no spacing given


def test_area_mm2_uses_spacing():
    mask = np.zeros((20, 20), bool)
    mask[5:10, 5:10] = True
    (reg,) = measure_regions(label_regions(mask), mask.astype(np.float32), spacing_mm=(0.5, 2.0))
    assert reg.area_mm2 == 25.0


def test_contrast_positive_for_bright_region():
    img = np.full((60, 60), 0.3, np.float32)
    img[20:40, 20:40] = 0.8
    mask = img > 0.5
    (reg,) = measure_regions(label_regions(mask), img)
    assert abs(reg.contrast - 0.5) < 1e-4


def test_filter_rank_and_relabel():
    mask = np.zeros((100, 100), bool)
    mask[5:10, 5:10] = True      # 25 px
    mask[20:40, 20:40] = True    # 400 px
    mask[60:70, 60:70] = True    # 100 px
    labels = label_regions(mask)
    regions = measure_regions(labels, mask.astype(np.float32))
    ranked = filter_and_rank(regions, RegionFilterParams(min_area_px=50, rank_by="area"))
    assert [r.area_px for r in ranked] == [400, 100]
    new_labels, renamed = relabel_by_rank(labels, ranked)
    assert [r.label for r in renamed] == [1, 2]
    assert (new_labels == 1).sum() == 400 and (new_labels == 2).sum() == 100
    assert new_labels[7, 7] == 0  # filtered-out region removed from the image
    table = regions_to_table(renamed)
    assert list(table["Region"]) == [1, 2]


def test_region_larger_than_brain_fraction_is_dropped():
    mask = np.zeros((50, 50), bool)
    mask[:, :40] = True
    regions = measure_regions(label_regions(mask), mask.astype(np.float32))
    assert filter_and_rank(regions, RegionFilterParams(max_brain_fraction=0.5), brain_area_px=2500) == []

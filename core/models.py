"""
Data models shared by every layer of NeuroSeg.

The UI, the pipeline, the database and the PDF report all exchange these
objects, so they always agree on field names and units.

Conventions (see the Phase 2 design document):
* working images are 2D float32 arrays with values in [0, 1];
* masks are 2D bool arrays with the same shape as the image;
* label images are 2D int32 arrays, 0 = background;
* areas and lengths are in pixels; mm values are added only when the
  pixel spacing is known (NIfTI files).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass

import numpy as np


@dataclass(frozen=True)
class ImageSource:
    """An uploaded file, decoded but not yet reduced to one 2D slice."""

    file_name: str
    file_hash: str  # sha256 of the raw bytes
    file_format: str  # "png" | "jpg" | "tiff" | "nifti"
    data: np.ndarray = field(repr=False)  # array exactly as decoded
    is_volume: bool  # True for NIfTI files with more than one slice
    channels: int  # 1 for gray, 3 or 4 for colour / multichannel 2D files
    spacing_mm: tuple[float, ...] | None  # voxel size from the NIfTI header


@dataclass(frozen=True)
class SliceSelection:
    """How the 2D working image was taken from the source."""

    axis: int | None = None  # 0, 1 or 2 for volumes; None for 2D files
    index: int | None = None  # slice index along `axis`
    volume_index: int | None = None  # 4D files only (e.g. time or sequence)
    channel: int | None = None  # colour files: chosen channel; None = luminance

    def describe(self) -> str:
        """Short human-readable description used in tables and reports."""
        parts = []
        if self.axis is not None:
            axis_name = {0: "sagittal", 1: "coronal", 2: "axial"}.get(self.axis, str(self.axis))
            parts.append(f"{axis_name} slice {self.index}")
        if self.volume_index is not None:
            parts.append(f"volume {self.volume_index}")
        if self.channel is not None:
            parts.append(f"channel {self.channel}")
        return ", ".join(parts) if parts else "2D image"


@dataclass
class WorkingImage:
    """The single 2D image that all processing stages operate on."""

    pixels: np.ndarray = field(repr=False)  # float32, (H, W), 0..1
    source: ImageSource
    selection: SliceSelection
    pixel_spacing_mm: tuple[float, float] | None  # (row, col) spacing if known

    @property
    def shape(self) -> tuple[int, int]:
        return self.pixels.shape  # type: ignore[return-value]


@dataclass
class SegmentationResult:
    """Output of one segmentation algorithm (stages 4 and 5) on one image."""

    algorithm: str  # key in pipeline.ALGORITHMS
    params: dict
    raw_mask: np.ndarray = field(repr=False)  # bool, directly from the algorithm
    refined_mask: np.ndarray = field(repr=False)  # bool, after morphology
    labels: np.ndarray = field(repr=False)  # int32 label image of refined_mask
    threshold_used: float | None  # threshold on the 0..255 scale, if any
    timing_ms: dict[str, float]  # median time per stage


@dataclass(frozen=True)
class RegionStats:
    """Measurements of one candidate region. Never a diagnosis."""

    label: int
    area_px: int
    perimeter_px: float
    centroid_xy: tuple[float, float]
    bbox_xywh: tuple[int, int, int, int]
    circularity: float
    solidity: float
    eccentricity: float
    extent: float
    mean_intensity: float
    contrast: float  # region mean minus mean of the surrounding ring
    area_mm2: float | None
    contour: np.ndarray = field(repr=False, compare=False)  # (N, 2) x, y points


@dataclass(frozen=True)
class EvaluationResult:
    """Comparison against a ground-truth mask. Exists only if one was given."""

    tp: int
    fp: int
    fn: int
    tn: int
    dice: float | None  # None means undefined (denominator is zero)
    iou: float | None
    sensitivity: float | None
    specificity: float | None
    specificity_region: str  # "brain_mask" or "whole_image"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Everything produced by one full run of the pipeline."""

    image: WorkingImage
    preprocessed: np.ndarray = field(repr=False)
    preprocessing_steps: list[str]
    brain_mask: np.ndarray = field(repr=False)
    brain_mask_enabled: bool
    segmentation: SegmentationResult
    regions: list[RegionStats]
    evaluation: EvaluationResult | None = None
    config: dict = field(default_factory=dict)  # full parameter set, JSON-safe
    saved_id: int | None = None  # database id once saved (Phase 5)
    truth_name: str | None = None  # file name of the ground-truth mask, if evaluated


def params_to_dict(params: object) -> dict:
    """Convert a parameter dataclass to a plain dict for JSON storage."""
    if params is None:
        return {}
    if is_dataclass(params):
        return asdict(params)  # type: ignore[arg-type]
    if isinstance(params, dict):
        return dict(params)
    raise TypeError(f"Cannot convert {type(params).__name__} to a parameter dict")

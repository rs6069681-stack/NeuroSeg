"""
The NeuroSeg pipeline: the one place that knows the order of the stages.

    1 load (image_loader)            -> WorkingImage
    2 preprocess (preprocessing_engine)
    3 brain extraction (brain_mask)  -> region of interest
    4 segmentation (one of ALGORITHMS)
    5 morphological refinement
    6 contour detection and region analysis
    7 evaluation, only if a ground-truth mask is given

The Streamlit pages, the batch script and the tests all call these
functions, so a number shown in the app and a number in the results table
are produced by exactly the same code.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import config
from core import brain_mask as bm
from core.errors import ParameterError
from core.metrics import evaluate
from core.models import AnalysisResult, SegmentationResult, WorkingImage, params_to_dict
from core.morphological_processing import MorphologyParams, refine
from core.preprocessing_engine import PreprocessParams, run_preprocessing
from core.region_analysis import (
    RegionFilterParams,
    filter_and_rank,
    label_regions,
    measure_regions,
    relabel_by_rank,
)
from core.threshold_segmentation import (
    AdaptiveThresholdParams,
    GlobalThresholdParams,
    OtsuParams,
    adaptive_threshold,
    global_threshold,
    otsu_threshold,
)
from core.unet_segmentation import UNetParams, unet_segment
from core.watershed_segmentation import WatershedParams, watershed_segment


# ---------------------------------------------------------------------------
# Algorithm registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    label: str
    params_class: type
    # Uniform signature: (image, roi, params) -> (mask, labels or None, threshold or None)
    run: Callable[[Any, np.ndarray, Any], tuple[np.ndarray, np.ndarray | None, float | None]]
    description: str
    kind: str = "classical"  # "classical" or "ai"
    # True: run() receives the WorkingImage instead of the preprocessed array
    needs_image: bool = False


def _run_global(img, roi, p):
    mask, t = global_threshold(img, roi, p)
    return mask, None, t


def _run_otsu(img, roi, p):
    mask, t = otsu_threshold(img, roi, p)
    return mask, None, t


def _run_adaptive(img, roi, p):
    mask, _ = adaptive_threshold(img, roi, p)
    return mask, None, None


def _run_watershed(img, roi, p):
    mask, labels, t = watershed_segment(img, roi, p)
    return mask, labels, t


def _run_unet(image, roi, p):
    return unet_segment(image, roi, p), None, None


ALGORITHMS: dict[str, AlgorithmSpec] = {
    "global": AlgorithmSpec(
        "global", config.ALGORITHM_LABELS["global"], GlobalThresholdParams, _run_global,
        "One fixed intensity threshold for the whole image, chosen by the user.",
    ),
    "adaptive": AlgorithmSpec(
        "adaptive", config.ALGORITHM_LABELS["adaptive"], AdaptiveThresholdParams, _run_adaptive,
        "A separate threshold for every pixel from the mean of its neighbourhood.",
    ),
    "otsu": AlgorithmSpec(
        "otsu", config.ALGORITHM_LABELS["otsu"], OtsuParams, _run_otsu,
        "Automatic threshold that best separates the brain histogram into two classes.",
    ),
    "watershed": AlgorithmSpec(
        "watershed", config.ALGORITHM_LABELS["watershed"], WatershedParams, _run_watershed,
        "Floods the gradient image from automatically placed markers.",
    ),
    "unet": AlgorithmSpec(
        "unet", config.ALGORITHM_LABELS["unet"], UNetParams, _run_unet,
        "A U-Net neural network trained on the LGG brain MRI dataset predicts a probability for every pixel.",
        kind="ai", needs_image=True,
    ),
}
CLASSICAL = [k for k, s in ALGORITHMS.items() if s.kind == "classical"]


def available_algorithms() -> list[str]:
    """Algorithms that can run right now (the U-Net needs PyTorch and its weights)."""
    from core.unet_segmentation import is_available
    return [k for k, s in ALGORITHMS.items() if s.kind == "classical" or is_available()]


def get_algorithm(name: str) -> AlgorithmSpec:
    if name not in ALGORITHMS:
        raise ParameterError(f"Unknown algorithm '{name}'. Choose one of: {', '.join(ALGORITHMS)}.")
    return ALGORITHMS[name]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    preprocess: PreprocessParams = field(default_factory=PreprocessParams)
    brain_mask_enabled: bool = True
    brain_mask: bm.BrainMaskParams = field(default_factory=bm.BrainMaskParams)
    algorithm: str = "otsu"
    algorithm_params: Any = None  # None -> defaults of the chosen algorithm
    morphology: MorphologyParams = field(default_factory=MorphologyParams)
    region_filter: RegionFilterParams = field(default_factory=RegionFilterParams)
    timing_repeats: int = config.DEFAULTS["timing_repeats"]

    def resolved_algorithm_params(self) -> Any:
        spec = get_algorithm(self.algorithm)
        if self.algorithm_params is None:
            return spec.params_class()
        if not isinstance(self.algorithm_params, spec.params_class):
            raise ParameterError(
                f"Parameters of type {type(self.algorithm_params).__name__} do not match "
                f"algorithm '{self.algorithm}'."
            )
        return self.algorithm_params

    def to_dict(self) -> dict:
        """JSON-safe description of every parameter (stored with each analysis)."""
        return {
            "preprocess": params_to_dict(self.preprocess),
            "brain_mask_enabled": self.brain_mask_enabled,
            "brain_mask": params_to_dict(self.brain_mask),
            "algorithm": self.algorithm,
            "algorithm_params": params_to_dict(self.resolved_algorithm_params()),
            "morphology": params_to_dict(self.morphology),
            "region_filter": params_to_dict(self.region_filter),
            "timing_repeats": self.timing_repeats,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        """Rebuild a config from to_dict() output (used by the batch script)."""
        algorithm = d.get("algorithm", "otsu")
        spec = get_algorithm(algorithm)
        return cls(
            preprocess=PreprocessParams(**d.get("preprocess", {})),
            brain_mask_enabled=bool(d.get("brain_mask_enabled", True)),
            brain_mask=bm.BrainMaskParams(**d.get("brain_mask", {})),
            algorithm=algorithm,
            algorithm_params=spec.params_class(**d.get("algorithm_params", {})),
            morphology=MorphologyParams(**d.get("morphology", {})),
            region_filter=RegionFilterParams(**d.get("region_filter", {})),
            timing_repeats=int(d.get("timing_repeats", config.DEFAULTS["timing_repeats"])),
        )


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
def _timed(fn: Callable[[], Any], repeats: int) -> tuple[Any, float]:
    """Run fn `repeats` times; return the last result and the median time (ms)."""
    repeats = max(int(repeats), 1)
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return result, statistics.median(times)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def preprocess_and_mask(
    image: WorkingImage, cfg: PipelineConfig
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float]]:
    """
    Stages 2-3. Returns (preprocessed, roi, steps, timing_ms).

    With brain extraction off, the ROI is the non-zero area of the image
    (correct for skull-stripped data such as BraTS), or the whole image.
    """
    (pre, steps), t_pre = _timed(lambda: run_preprocessing(image.pixels, cfg.preprocess), 1)
    if cfg.brain_mask_enabled:
        roi, t_mask = _timed(lambda: bm.extract_brain_mask(image.pixels, cfg.brain_mask), 1)
    else:
        roi, t_mask = _timed(lambda: bm.foreground_mask(image.pixels), 1)
    return pre, roi, steps, {"preprocess_ms": t_pre, "brain_mask_ms": t_mask}


def segment(pre: np.ndarray, roi: np.ndarray, cfg: PipelineConfig, image: WorkingImage | None = None) -> SegmentationResult:
    """Stages 4-5 for the configured algorithm, each timed (median of repeats)."""
    spec = get_algorithm(cfg.algorithm)
    params = cfg.resolved_algorithm_params()
    if spec.needs_image:
        if image is None:
            raise ParameterError(f"{spec.label} needs the original image, not only the preprocessed one.")
        source = image
        repeats = min(cfg.timing_repeats, 3)  # a network pass is slow on a CPU
    else:
        source, repeats = pre, cfg.timing_repeats
    (raw_mask, _basins, threshold), t_seg = _timed(lambda: spec.run(source, roi, params), repeats)
    refined, t_ref = _timed(lambda: refine(raw_mask, roi, cfg.morphology), cfg.timing_repeats)
    return SegmentationResult(
        algorithm=spec.name,
        params=params_to_dict(params),
        raw_mask=raw_mask,
        refined_mask=refined,
        labels=label_regions(refined),
        threshold_used=threshold,
        timing_ms={
            "segmentation_ms": round(t_seg, 3),
            "refinement_ms": round(t_ref, 3),
            "total_ms": round(t_seg + t_ref, 3),
        },
    )


def analyse_regions(seg: SegmentationResult, image: WorkingImage, roi: np.ndarray, cfg: PipelineConfig):
    """Stage 6: measure, filter, rank and renumber candidate regions in place."""
    regions = measure_regions(seg.labels, image.pixels, roi, image.pixel_spacing_mm)
    ranked = filter_and_rank(regions, cfg.region_filter, int(roi.sum()))
    seg.labels, ranked = relabel_by_rank(seg.labels, ranked)
    seg.refined_mask = seg.labels > 0
    return ranked


def run_analysis(
    image: WorkingImage,
    cfg: PipelineConfig | None = None,
    truth: np.ndarray | None = None,
    pre_and_roi: tuple[np.ndarray, np.ndarray, list[str], dict[str, float]] | None = None,
) -> AnalysisResult:
    """
    Run stages 2-7 on one working image.

    `pre_and_roi` lets callers (the comparison engine, cached UI pages) pass
    an already computed preprocess_and_mask() result so every algorithm sees
    the identical input.
    """
    cfg = cfg or PipelineConfig()
    pre, roi, steps, shared_timing = pre_and_roi or preprocess_and_mask(image, cfg)
    seg = segment(pre, roi, cfg, image)
    seg.timing_ms.update({k: round(v, 3) for k, v in shared_timing.items()})
    regions = analyse_regions(seg, image, roi, cfg)
    evaluation = evaluate(seg.refined_mask, truth, roi) if truth is not None else None
    return AnalysisResult(
        image=image,
        preprocessed=pre,
        preprocessing_steps=steps,
        brain_mask=roi,
        brain_mask_enabled=cfg.brain_mask_enabled,
        segmentation=seg,
        regions=regions,
        evaluation=evaluation,
        config=cfg.to_dict(),
    )

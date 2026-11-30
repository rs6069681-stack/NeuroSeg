"""
Algorithm comparison: run several segmentation algorithms on the same image.

Preprocessing and brain extraction are computed once and shared, which
guarantees that every algorithm receives identical input. Only the
segmentation and refinement stages are timed per algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from core.models import AnalysisResult, WorkingImage
from core.pipeline import ALGORITHMS, PipelineConfig, get_algorithm, preprocess_and_mask, run_analysis


@dataclass
class ComparisonResult:
    results: dict[str, AnalysisResult]
    summary: pd.DataFrame


def compare_algorithms(
    image: WorkingImage,
    base_cfg: PipelineConfig | None = None,
    algorithms: dict[str, Any] | None = None,
    truth: np.ndarray | None = None,
) -> ComparisonResult:
    """
    `algorithms` maps algorithm name -> params object (None = defaults).
    By default all registered algorithms are run with default parameters.
    """
    base_cfg = base_cfg or PipelineConfig()
    algorithms = algorithms if algorithms is not None else {name: None for name in ALGORITHMS}
    shared = preprocess_and_mask(image, base_cfg)

    results: dict[str, AnalysisResult] = {}
    for name, params in algorithms.items():
        get_algorithm(name)  # validates the name early with a clear message
        cfg = replace(base_cfg, algorithm=name, algorithm_params=params)
        results[name] = run_analysis(image, cfg, truth=truth, pre_and_roi=shared)

    return ComparisonResult(results=results, summary=summarise(results))


def summarise(results: dict[str, AnalysisResult]) -> pd.DataFrame:
    """One row per algorithm. Metric columns appear only if ground truth was used."""
    rows = []
    for name, res in results.items():
        seg = res.segmentation
        areas = [r.area_px for r in res.regions]
        row = {
            "Algorithm": ALGORITHMS[name].label,
            "key": name,
            "Time (ms)": seg.timing_ms["total_ms"],
            "Regions": len(res.regions),
            "Total area (px)": int(sum(areas)),
            "Largest region (px)": int(max(areas)) if areas else 0,
            "Threshold (0-255)": round(seg.threshold_used, 1) if seg.threshold_used is not None else None,
        }
        if res.evaluation is not None:
            ev = res.evaluation
            row.update({
                "Dice": ev.dice,
                "IoU": ev.iou,
                "Sensitivity": ev.sensitivity,
                "Specificity": ev.specificity,
            })
        rows.append(row)
    return pd.DataFrame(rows)

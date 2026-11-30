"""
Session state shared between pages.

Streamlit reruns the page script on every interaction, so the current work
is kept in st.session_state. This module is the only place that knows the
key names, and it guarantees that results from an old image are cleared
whenever a new image (or new preprocessing) replaces it.

Widget values use keys starting with "w_". Streamlit normally forgets a
widget's value when you leave its page; keep_widget_state() re-assigns them
on every run so parameters survive page changes.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import streamlit as st

import config
from core.brain_mask import BrainMaskParams
from core.morphological_processing import MorphologyParams
from core.preprocessing_engine import PreprocessParams
from core.region_analysis import RegionFilterParams
from core.threshold_segmentation import AdaptiveThresholdParams, GlobalThresholdParams, OtsuParams
from core.unet_segmentation import UNetParams
from core.watershed_segmentation import WatershedParams

# Data keys, in pipeline order. Clearing one clears everything after it.
SOURCE = "source"
SOURCE_RAW = "source_raw"  # bytes of the uploaded file, written to data/uploads/ on save
IMAGE = "image"
PREPROCESSED = "preprocessed"  # tuple from pipeline.preprocess_and_mask
ANALYSIS = "analysis"
COMPARISON = "comparison"
TRUTH = "truth"
HISTORY = "session_history"  # list of short dicts for the dashboard (this session)

# What becomes invalid when a key changes.
_DEPENDENTS: dict[str, list[str]] = {
    SOURCE: [IMAGE, TRUTH, PREPROCESSED, ANALYSIS, COMPARISON],
    IMAGE: [TRUTH, PREPROCESSED, ANALYSIS, COMPARISON],
    PREPROCESSED: [ANALYSIS, COMPARISON],
    ANALYSIS: [],
    COMPARISON: [],
    TRUTH: [],
}

# Parameter dataclasses whose fields become widget keys "w_<prefix>_<field>".
PARAM_GROUPS: dict[str, type] = {
    "pre": PreprocessParams,
    "brain": BrainMaskParams,
    "global": GlobalThresholdParams,
    "otsu": OtsuParams,
    "adaptive": AdaptiveThresholdParams,
    "watershed": WatershedParams,
    "unet": UNetParams,
    "morph": MorphologyParams,
    "filter": RegionFilterParams,
}


def init() -> None:
    """Create default widget values once, and keep them across pages."""
    ss = st.session_state
    for prefix, cls in PARAM_GROUPS.items():
        defaults = cls()
        for f in fields(cls):
            ss.setdefault(f"w_{prefix}_{f.name}", getattr(defaults, f.name))
    ss.setdefault("w_brain_enabled", True)
    ss.setdefault("w_algorithm", "otsu")
    ss.setdefault("w_timing_repeats", config.DEFAULTS["timing_repeats"])
    ss.setdefault(HISTORY, [])
    keep_widget_state()


def keep_widget_state() -> None:
    """Re-assign widget keys so Streamlit does not drop them between pages."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("w_"):
            st.session_state[key] = st.session_state[key]


def params(prefix: str) -> Any:
    """Build a parameter dataclass from the current widget values."""
    cls = PARAM_GROUPS[prefix]
    values = {f.name: st.session_state[f"w_{prefix}_{f.name}"] for f in fields(cls)}
    return cls(**values)


def reset_params(prefix: str) -> None:
    """Restore the defaults of one parameter group."""
    cls = PARAM_GROUPS[prefix]
    defaults = cls()
    for f in fields(cls):
        st.session_state[f"w_{prefix}_{f.name}"] = getattr(defaults, f.name)


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def set(key: str, value: Any) -> None:  # noqa: A001 - mirrors st.session_state
    """Store a value and clear every result that depends on it."""
    clear_after(key)
    st.session_state[key] = value


def clear_after(key: str) -> None:
    """Remove every result that was computed from `key`."""
    for later in _DEPENDENTS.get(key, []):
        st.session_state.pop(later, None)


def clear_from(key: str) -> None:
    """Remove `key` and everything after it."""
    st.session_state.pop(key, None)
    clear_after(key)


def pipeline_config(algorithm: str | None = None, algorithm_params: Any = None):
    """PipelineConfig from the current widget values (all pages share it)."""
    from core.pipeline import PipelineConfig  # local import keeps start-up light

    algorithm = algorithm or st.session_state["w_algorithm"]
    if algorithm_params is None:
        algorithm_params = params(algorithm)
    return PipelineConfig(
        preprocess=params("pre"),
        brain_mask_enabled=bool(st.session_state["w_brain_enabled"]),
        brain_mask=params("brain"),
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        morphology=params("morph"),
        region_filter=params("filter"),
        timing_repeats=int(st.session_state["w_timing_repeats"]),
    )


def preprocessing_signature() -> tuple:
    """Identifies the input of stages 2-3, to know when they must be recomputed."""
    image = st.session_state.get(IMAGE)
    if image is None:
        return ()
    return (
        image.source.file_hash,
        image.selection,
        params("pre"),
        bool(st.session_state["w_brain_enabled"]),
        params("brain"),
    )

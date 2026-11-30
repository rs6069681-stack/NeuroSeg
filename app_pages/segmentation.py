"""Segmentation page: choose an algorithm, tune it, run it and inspect the masks."""

from __future__ import annotations

import streamlit as st

import config
from core.errors import NeuroSegError
from core.pipeline import ALGORITHMS
from ui import state
from ui.components import image_row, metric_cards, require, show_error
from ui.param_widgets import algorithm_controls, filter_controls, refinement_controls
from ui.theme import page_header
from ui.workflow import ensure_preprocessed, run_single, save_current
from utils.image_utils import draw_regions, make_overlay


def _is_stale(analysis) -> bool:
    """True if any setting changed since this result was computed."""
    try:
        current = state.pipeline_config(analysis.segmentation.algorithm).to_dict()
    except NeuroSegError:
        return True
    return current != analysis.config


def main() -> None:
    page_header("Segmentation", "Select one of four classical algorithms or the optional AI (U-Net), adjust its parameters and run it.")
    if not require(state.IMAGE, "No image loaded yet.", "app_pages/upload.py", "Go to MRI Upload"):
        return
    try:
        pre = ensure_preprocessed()
    except NeuroSegError as exc:
        show_error(exc)
        st.page_link("app_pages/preprocessing.py", label="Adjust preprocessing", icon=":material/tune:")
        return

    controls, view = st.columns([1, 2.6], gap="large")
    with controls:
        with st.container(border=True):
            name = st.selectbox("Algorithm", list(ALGORITHMS), key="w_algorithm",
                                format_func=lambda k: ALGORITHMS[k].label)
            st.caption(ALGORITHMS[name].description)
            algorithm_controls(name)
            with st.expander("Morphological refinement"):
                refinement_controls()
            with st.expander("Candidate filtering"):
                filter_controls()
            with st.expander("Timing"):
                st.number_input("Repeats per timing (median reported)", 1, 20, key="w_timing_repeats")
            run = st.button("Run segmentation", type="primary", icon=":material/play_arrow:", width="stretch")

    with view:
        if run:
            try:
                with st.spinner("Segmenting..."):
                    run_single(name)
            except NeuroSegError as exc:
                show_error(exc)
                return

        analysis = state.get(state.ANALYSIS)
        if analysis is None:
            st.info("Choose an algorithm and press **Run segmentation**.", icon=":material/play_arrow:")
            image_row([(pre["pre"], "Preprocessed input")])
            return

        seg = analysis.segmentation
        if _is_stale(analysis):
            st.warning("Settings have changed since this result was produced. Press **Run segmentation** to update it.",
                       icon=":material/sync_problem:")
        total_area = sum(r.area_px for r in analysis.regions)
        metric_cards([
            ("Algorithm", ALGORITHMS[seg.algorithm].label),
            ("Threshold", f"{seg.threshold_used:.0f}" if seg.threshold_used is not None else "Local (per pixel)"),
            ("Candidate regions", str(len(analysis.regions))),
            ("Total candidate area", f"{total_area:,} px"),
            ("Processing time", f"{seg.timing_ms['total_ms']:.2f} ms", f"median of {analysis.config['timing_repeats']} runs"),
        ])
        color = config.ALGORITHM_COLORS[seg.algorithm]
        image_row([
            (analysis.preprocessed, "Preprocessed input"),
            (make_overlay(analysis.preprocessed, seg.raw_mask, color, 0.45), "Raw algorithm output"),
            (draw_regions(make_overlay(analysis.preprocessed, seg.refined_mask, color, 0.3), analysis.regions, color),
             "Refined candidates with contours"),
        ])
        st.caption(
            f"Raw output: {int(seg.raw_mask.sum()):,} px. After refinement and filtering: "
            f"{int(seg.refined_mask.sum()):,} px in {len(analysis.regions)} candidate region(s). "
            "Candidate regions are areas for review, not diagnoses."
        )
        if not analysis.regions:
            st.info("No candidate region passed the filters. Try a different threshold, polarity or minimum area.")
        c1, c2 = st.columns([1, 2])
        with c1:
            if st.button("Save analysis to history", icon=":material/save:", disabled=_is_stale(analysis)):
                try:
                    aid = save_current(analysis)
                    st.toast(f"Saved as analysis #{aid}", icon=":material/check_circle:")
                except Exception as exc:  # disk or database problem
                    show_error(exc)
        with c2:
            if analysis.saved_id is not None:
                st.caption(f"Saved as analysis #{analysis.saved_id}. View it on the Analysis History page.")
        st.page_link("app_pages/region_analysis.py", label="Next: Region Analysis", icon=":material/arrow_forward:")


main()

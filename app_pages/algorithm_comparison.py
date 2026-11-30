"""Algorithm Comparison page: run several algorithms on the same image, side by side."""

from __future__ import annotations

import streamlit as st

import config
from core.errors import NeuroSegError
from core.pipeline import ALGORITHMS, available_algorithms
from ui import state
from ui.components import algorithm_hex, bar_chart, require, show_error, show_image
from ui.param_widgets import algorithm_controls
from ui.theme import page_header
from ui.workflow import ensure_preprocessed, run_comparison
from utils.image_utils import draw_regions, make_overlay


def main() -> None:
    page_header("Algorithm Comparison",
                "Every selected algorithm receives the identical preprocessed image and brain region, "
                "so differences come from the algorithms alone.")
    if not require(state.IMAGE, "No image loaded yet.", "app_pages/upload.py", "Go to MRI Upload"):
        return
    try:
        ensure_preprocessed()
    except NeuroSegError as exc:
        show_error(exc)
        return

    with st.container(border=True):
        chosen = st.multiselect("Algorithms to compare", list(ALGORITHMS), default=available_algorithms(),
                                format_func=lambda k: ALGORITHMS[k].label)
        with st.expander("Parameters of each algorithm (shared with the Segmentation page)"):
            cols = st.columns(max(len(chosen), 1))
            for col, name in zip(cols, chosen):
                with col:
                    st.markdown(f"**{ALGORITHMS[name].label}**")
                    algorithm_controls(name)
        st.caption("Preprocessing, brain extraction, refinement and filtering use the current settings from the other pages.")
        run = st.button("Run comparison", type="primary", icon=":material/compare:", disabled=not chosen)

    if run:
        try:
            with st.spinner("Running all selected algorithms..."):
                run_comparison(chosen)
        except NeuroSegError as exc:
            show_error(exc)
            return

    comparison = state.get(state.COMPARISON)
    if comparison is None:
        st.info("Select the algorithms and press **Run comparison**.", icon=":material/compare:")
        return

    names = list(comparison.results)
    st.markdown("#### Segmentation output")
    for row_start in range(0, len(names), 4):
        cols = st.columns(4)
        for col, name in zip(cols, names[row_start:row_start + 4]):
            res = comparison.results[name]
            color = config.ALGORITHM_COLORS[name]
            with col:
                overlay = draw_regions(make_overlay(res.preprocessed, res.segmentation.refined_mask, color, 0.3),
                                       res.regions, color, draw_boxes=False)
                show_image(overlay, ALGORITHMS[name].label)
                st.caption(f"{len(res.regions)} region(s) · {res.segmentation.timing_ms['total_ms']:.2f} ms")

    st.markdown("#### Summary")
    summary = comparison.summary.drop(columns=["key"])
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("Dice", "IoU", "Sensitivity", "Specificity") if c in summary})
    st.download_button("Download summary (CSV)", summary.to_csv(index=False).encode("utf-8"),
                       file_name="neuroseg_comparison.csv", mime="text/csv", icon=":material/download:")
    if "Dice" not in comparison.summary.columns:
        st.caption(config.NO_GROUND_TRUTH_TEXT + " Add a ground-truth mask on the Research Evaluation page to score these results.")

    colors = [algorithm_hex(k) for k in comparison.summary["key"]]
    c1, c2, c3 = st.columns(3)
    with c1:
        bar_chart(comparison.summary, "Algorithm", "Time (ms)", "Processing time (median)", colors, "ms")
    with c2:
        bar_chart(comparison.summary, "Algorithm", "Regions", "Candidate regions", colors, "count")
    with c3:
        bar_chart(comparison.summary, "Algorithm", "Total area (px)", "Total candidate area", colors, "px")
    st.caption("Timing covers segmentation and refinement only; it depends on this computer and image size.")


main()

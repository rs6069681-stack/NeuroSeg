"""Preprocessing page: denoise, enhance and extract the brain region."""

from __future__ import annotations

import streamlit as st

from core.brain_mask import head_coverage
from core.errors import NeuroSegError
from ui import state
from ui.components import histogram_chart, image_row, metric_cards, require, show_error
from utils.image_utils import make_overlay
from ui.theme import page_header
from ui.workflow import ensure_preprocessed


def _controls() -> None:
    st.markdown("**Noise reduction**")
    st.toggle("Median filter", key="w_pre_median_enabled",
              help="Replaces each pixel with the median of its neighbourhood. Removes salt-and-pepper noise.")
    if st.session_state["w_pre_median_enabled"]:
        st.select_slider("Median kernel size", options=[3, 5, 7], key="w_pre_median_ksize")
    st.toggle("Gaussian filter", key="w_pre_gaussian_enabled",
              help="Weighted average with Gaussian weights. Smooths fine noise.")
    if st.session_state["w_pre_gaussian_enabled"]:
        st.select_slider("Gaussian kernel size", options=[3, 5, 7, 9, 11], key="w_pre_gaussian_ksize")
        st.slider("Gaussian sigma", 0.1, 5.0, step=0.1, key="w_pre_gaussian_sigma")

    st.markdown("**Contrast enhancement**")
    st.toggle("Linear contrast stretch", key="w_pre_stretch_enabled",
              help="Maps the chosen low and high percentiles to black and white.")
    if st.session_state["w_pre_stretch_enabled"]:
        st.slider("Lower percentile", 0.0, 20.0, step=0.5, key="w_pre_stretch_low_pct")
        st.slider("Upper percentile", 80.0, 100.0, step=0.5, key="w_pre_stretch_high_pct")
    st.toggle("CLAHE", key="w_pre_clahe_enabled",
              help="Contrast Limited Adaptive Histogram Equalisation: equalises contrast tile by tile, "
                   "with a clip limit that stops noise being amplified.")
    if st.session_state["w_pre_clahe_enabled"]:
        st.slider("CLAHE clip limit", 0.5, 8.0, step=0.5, key="w_pre_clahe_clip_limit")
        st.slider("CLAHE tile grid", 2, 16, step=1, key="w_pre_clahe_tile_grid")
    st.toggle("Min-max normalisation", key="w_pre_normalize_enabled")

    st.markdown("**Brain extraction**")
    st.toggle("Remove skull before segmentation", key="w_brain_enabled",
              help="Otsu threshold, erosion, largest component, hole filling, dilation. "
                   "Switch off for images that are already skull-stripped (e.g. BraTS); the "
                   "non-zero area of the image is then used as the brain region.")
    if st.session_state["w_brain_enabled"]:
        st.slider("Smoothing sigma", 0.0, 5.0, step=0.5, key="w_brain_smooth_sigma")
        st.slider("Erosion radius (px)", 0, 15, step=1, key="w_brain_erode_radius",
                  help="Larger values cut thicker links between brain and skull.")

    if st.button("Reset to defaults", icon=":material/restart_alt:"):
        state.reset_params("pre")
        state.reset_params("brain")
        st.session_state["w_brain_enabled"] = True
        st.rerun()


def main() -> None:
    page_header("Preprocessing", "Reduce noise, enhance contrast and isolate the brain. Results update as you change settings.")
    if not require(state.IMAGE, "No image loaded yet.", "app_pages/upload.py", "Go to MRI Upload"):
        return
    image = state.get(state.IMAGE)

    controls, view = st.columns([1, 2.6], gap="large")
    with controls:
        with st.container(border=True):
            _controls()

    with view:
        try:
            result = ensure_preprocessed()
        except NeuroSegError as exc:
            show_error(exc)
            return
        pre, roi = result["pre"], result["roi"]
        metric_cards([
            ("Steps applied", str(len(result["steps"]))),
            ("Brain region", f"{roi.mean():.1%}", "of the image"),
            ("Preprocessing", f"{result['timing']['preprocess_ms']:.1f} ms"),
            ("Brain extraction", f"{result['timing']['brain_mask_ms']:.1f} ms"),
        ])
        tab1, tab2, tab3 = st.tabs(["Original vs enhanced", "Brain region", "Histograms"])
        with tab1:
            image_row([(image.pixels, "Original"), (pre, "Preprocessed")])
            st.caption("Applied in order: " + (" → ".join(result["steps"]) if result["steps"] else "nothing (all steps off)"))
        with tab2:
            label = "Brain mask (skull removed)" if st.session_state["w_brain_enabled"] else "Non-zero image area"
            image_row([(make_overlay(image.pixels, roi, (47, 128, 209), 0.35), f"{label}, overlaid"),
                       (roi, label)])
            st.caption("All segmentation, measurements and specificity are restricted to this region.")
            if st.session_state["w_brain_enabled"] and head_coverage(image.pixels, roi) > 0.97:
                st.warning("The brain region covers almost the whole head. If this image still shows the skull, "
                           "brain extraction has probably kept it: try a larger erosion radius. If the image is "
                           "already skull-stripped, switch brain extraction off.", icon=":material/warning:")
        with tab3:
            histogram_chart({"Original": image.pixels, "Preprocessed": pre}, mask=roi,
                            title="Intensity histogram inside the brain region")

    st.page_link("app_pages/segmentation.py", label="Next: Segmentation", icon=":material/arrow_forward:")


main()

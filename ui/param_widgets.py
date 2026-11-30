"""
Parameter controls for the segmentation algorithms, refinement and filtering.

Widgets write straight into st.session_state["w_<group>_<field>"], which
ui.state.params() turns back into the parameter dataclasses.
"""

from __future__ import annotations

import streamlit as st

import config

POLARITY_HELP = (
    "Bright: candidates brighter than surrounding tissue (typical on FLAIR, T2, contrast-enhanced T1). "
    "Dark: candidates darker (often on plain T1)."
)


def _polarity(group: str) -> None:
    st.radio("Target intensity", ["bright", "dark"], key=f"w_{group}_polarity", horizontal=True,
             format_func=str.capitalize, help=POLARITY_HELP)


def algorithm_controls(name: str) -> None:
    """Controls for one algorithm's parameters."""
    if name == "global":
        _polarity("global")
        st.slider("Threshold T (0-255)", 0, 255, key="w_global_threshold",
                  help="Pixels above T (bright) or below T (dark) become foreground.")
    elif name == "otsu":
        _polarity("otsu")
        st.caption("No parameters: the threshold is computed automatically from the histogram of the brain region.")
    elif name == "adaptive":
        _polarity("adaptive")
        st.radio("Local mean", ["gaussian", "mean"], key="w_adaptive_method", horizontal=True,
                 format_func=lambda m: "Gaussian-weighted" if m == "gaussian" else "Plain mean")
        st.slider("Block size (px, odd)", 3, 151, step=2, key="w_adaptive_block_size",
                  help="Size of the neighbourhood used for each pixel's threshold.")
        st.slider("Constant C", -50.0, 50.0, step=1.0, key="w_adaptive_c",
                  help="Threshold = local mean − C. Negative C keeps only pixels clearly brighter than their surroundings.")
    elif name == "watershed":
        _polarity("watershed")
        st.slider("Sure-foreground fraction", 0.1, 0.9, step=0.05, key="w_watershed_fg_fraction",
                  help="Pixels farther from the edge than this fraction of each region's maximum "
                       "distance become seeds. Higher values split touching regions more readily.")
        st.slider("Background dilation radius (px)", 1, 15, step=1, key="w_watershed_bg_dilate_radius")
    elif name == "unet":
        from core.unet_segmentation import availability
        ok, why = availability()
        if not ok:
            st.warning(why, icon=":material/warning:")
        st.slider("Probability threshold", 0.05, 0.95, step=0.05, key="w_unet_threshold",
                  help="A pixel becomes a candidate when the network's probability is above this value.")
        st.toggle("Keep only pixels inside the brain region", key="w_unet_restrict_to_brain")
        st.radio("Channel order used in training", ["rgb", "bgr"], key="w_unet_channel_order", horizontal=True,
                 format_func=str.upper,
                 help="RGB if the training notebook read images with PIL / skimage / tifffile; BGR if it used cv2.imread.")
        st.caption(config.UNET_REPORTED_RESULT + " Best suited to LGG-style 3-channel .tif slices; "
                   "on other images every channel is the same slice, which the network never saw in training.")


def refinement_controls() -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.toggle("Opening", key="w_morph_open_enabled", help="Removes specks and thin spurs.")
        st.slider("Opening radius", 1, 10, key="w_morph_open_radius",
                  disabled=not st.session_state["w_morph_open_enabled"])
        st.toggle("Fill holes", key="w_morph_fill_enabled")
    with c2:
        st.toggle("Closing", key="w_morph_close_enabled", help="Bridges small gaps and smooths outlines.")
        st.slider("Closing radius", 1, 10, key="w_morph_close_radius",
                  disabled=not st.session_state["w_morph_close_enabled"])
        st.toggle("Remove small objects", key="w_morph_remove_small_enabled")
    st.number_input("Minimum object area (px)", 1, 100000, step=10, key="w_morph_min_area_px",
                    disabled=not st.session_state["w_morph_remove_small_enabled"])


def filter_controls() -> None:
    st.number_input("Minimum candidate area (px)", 1, 100000, step=10, key="w_filter_min_area_px")
    st.slider("Maximum size (fraction of brain region)", 0.05, 1.0, step=0.05,
              key="w_filter_max_brain_fraction",
              help="Larger regions are usually a whole tissue class rather than a focal candidate.")
    st.radio("Rank candidates by", ["area", "contrast"], key="w_filter_rank_by", horizontal=True,
             format_func=str.capitalize)

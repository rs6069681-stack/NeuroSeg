"""Region Analysis page: contours, bounding boxes and measurements of each candidate."""

from __future__ import annotations

import numpy as np
import streamlit as st

import config
from core.pipeline import ALGORITHMS
from core.region_analysis import regions_to_table
from ui import state
from ui.components import bar_chart, caption, metric_cards, require, scatter_chart, show_image
from ui.theme import page_header
from utils.image_utils import draw_regions


def main() -> None:
    page_header("Region Analysis", "Measurements of every candidate region from the latest segmentation run.")
    if not require(state.ANALYSIS, "Run a segmentation first.", "app_pages/segmentation.py", "Go to Segmentation"):
        return
    analysis = state.get(state.ANALYSIS)
    seg = analysis.segmentation
    regions = analysis.regions
    color = config.ALGORITHM_COLORS[seg.algorithm]
    st.caption(f"Algorithm: **{ALGORITHMS[seg.algorithm].label}** · image: **{analysis.image.source.file_name}** "
               f"({analysis.image.selection.describe()})")

    if not regions:
        st.info("The latest run found no candidate regions, so there is nothing to measure.")
        return

    areas = np.array([r.area_px for r in regions])
    has_mm = regions[0].area_mm2 is not None
    metric_cards([
        ("Candidate regions", str(len(regions))),
        ("Largest region", f"{areas.max():,} px" + (f" ({regions[int(np.argmax(areas))].area_mm2} mm²)" if has_mm else "")),
        ("Total area", f"{areas.sum():,} px"),
        ("Brain region covered", f"{areas.sum() / max(int(analysis.brain_mask.sum()), 1):.2%}"),
        ("Units", "pixels and mm²" if has_mm else "pixels", "" if has_mm else "file has no physical spacing"),
    ])

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        c1, c2, c3 = st.columns(3)
        show_boxes = c1.toggle("Bounding boxes", value=True)
        show_labels = c2.toggle("Region numbers", value=True)
        on_original = c3.toggle("Original image", value=False, help="Draw on the original instead of the preprocessed image.")
        base = analysis.image.pixels if on_original else analysis.preprocessed
        show_image(draw_regions(base, regions, color, show_boxes, show_labels),
                   "Contours (outline), bounding boxes and centroids (+)")
    with right:
        caption("Inspect one region")
        chosen = st.selectbox("Region", [r.label for r in regions], format_func=lambda l: f"Region {l}")
        reg = next(r for r in regions if r.label == chosen)
        x, y, w, h = reg.bbox_xywh
        pad = max(10, int(0.3 * max(w, h)))
        H, W = base.shape
        y0, y1, x0, x1 = max(y - pad, 0), min(y + h + pad, H), max(x - pad, 0), min(x + w + pad, W)
        crop = draw_regions(base, [reg], color, True, False)[y0:y1, x0:x1]
        show_image(crop, f"Region {reg.label}, zoomed", width=320)
        metric_cards([
            ("Area", f"{reg.area_px:,} px" + (f" · {reg.area_mm2} mm²" if reg.area_mm2 is not None else "")),
            ("Perimeter", f"{reg.perimeter_px:.1f} px"),
            ("Circularity", f"{reg.circularity:.3f}"),
            ("Solidity", f"{reg.solidity:.3f}"),
            ("Eccentricity", f"{reg.eccentricity:.3f}"),
            ("Contrast", f"{reg.contrast:+.3f}", "inside minus surrounding ring"),
        ])

    st.markdown("#### Region measurements")
    table = regions_to_table(regions)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"neuroseg_regions_{seg.algorithm}.csv", mime="text/csv",
                       icon=":material/download:")
    with st.expander("What the measurements mean"):
        st.markdown(
            "- **Circularity** = 4πA / P², 1.0 for a perfect disc, lower for irregular outlines.\n"
            "- **Solidity** = area / convex-hull area, lower when the outline has concavities.\n"
            "- **Eccentricity** of the ellipse with the same second moments: 0 = circle, near 1 = elongated.\n"
            "- **Extent** = area / bounding-box area.\n"
            "- **Contrast** = mean intensity inside the region minus the mean of a 5-pixel ring around it "
            "(within the brain region), on the 0-1 working scale.\n\n"
            "These are geometric and intensity descriptors only. They do not indicate whether a region is a tumour."
        )

    c1, c2 = st.columns(2)
    with c1:
        df = table.assign(Region=table["Region"].map(lambda v: f"R{v}"))
        bar_chart(df, "Region", "Area (px)", "Area of each candidate region", y_title="Area (px)")
    with c2:
        scatter_chart(table.assign(Label=table["Region"].map(lambda v: f"R{v}")),
                      "Area (px)", "Circularity", "Label", "Size vs shape")


main()

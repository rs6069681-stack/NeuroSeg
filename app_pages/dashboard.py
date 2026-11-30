"""Home Dashboard: project overview, session activity and the available algorithms."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.pipeline import ALGORITHMS
from ui import state
from ui.components import algorithm_hex, bar_chart, disclaimer, metric_cards, panel, show_error
from ui.workflow import get_db
from ui.theme import page_header

PIPELINE = [
    ("1 · Load", "PNG, JPG, TIFF or one slice of a NIfTI volume, scaled to 0-1."),
    ("2 · Preprocess", "Median and Gaussian filtering, contrast stretch, CLAHE."),
    ("3 · Brain region", "Classical skull removal so the skull is never a candidate."),
    ("4 · Segment", "Global, adaptive, Otsu or marker-controlled watershed."),
    ("5 · Refine", "Opening, closing, hole filling, small-object removal."),
    ("6 · Measure", "Contours, area, perimeter, centroid, box and shape."),
    ("7 · Evaluate", "Dice, IoU, sensitivity, specificity, only with ground truth."),
]


def main() -> None:
    page_header(
        "NeuroSeg research dashboard",
        "Brain tumour region detection and segmentation using traditional image processing. "
        "Four classical algorithms, plus an optional AI (U-Net) model for comparison.",
        eyebrow="Home",
    )
    disclaimer()
    st.write("")

    image = state.get(state.IMAGE)
    try:
        stats = get_db().stats()
    except Exception as exc:  # e.g. database file locked or unreadable
        show_error(exc)
        stats = None
    session_runs = len(state.get(state.HISTORY, []))
    metric_cards([
        ("Images processed", str(stats["images"]) if stats else "-", "distinct image slices saved"),
        ("Saved analyses", str(stats["analyses"]) if stats else "-", f"{session_runs} run(s) this session"),
        ("With ground truth", str(stats["evaluated"]) if stats else "-", "analyses with Dice / IoU"),
        ("PDF reports", str(stats["reports"]) if stats else "-"),
        ("Current image", image.source.file_name if image else "None",
         image.selection.describe() if image else "upload to begin"),
    ])

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown("#### Recent analyses")
        recent = stats["recent"] if stats else None
        if recent is not None and not recent.empty:
            view = recent[["id", "created_at", "file_name", "algorithm", "region_count", "dice"]].assign(
                created_at=recent["created_at"].str.replace("T", " "),
                algorithm=recent["algorithm"].map(lambda k: ALGORITHMS[k].label if k in ALGORITHMS else k),
            ).rename(columns={"id": "ID", "created_at": "Saved", "file_name": "File", "algorithm": "Algorithm",
                              "region_count": "Regions", "dice": "Dice"})
            st.dataframe(view, hide_index=True, width="stretch",
                         column_config={"Dice": st.column_config.NumberColumn(format="%.3f")})
            st.page_link("app_pages/history.py", label="Open full history", icon=":material/history:")
        else:
            st.info("No saved analyses yet.", icon=":material/history:")
        st.page_link("app_pages/upload.py", label="Start a new analysis", icon=":material/upload_file:")
        if stats and stats["per_algorithm"]:
            # Show every algorithm, including those with no saved analyses yet.
            counts = {k: int(stats["per_algorithm"].get(k, 0)) for k in ALGORITHMS}
            df = pd.DataFrame({"key": list(counts), "Saved": list(counts.values())})
            df["Algorithm"] = df["key"].map(lambda k: ALGORITHMS[k].label if k in ALGORITHMS else k)
            bar_chart(df, "Algorithm", "Saved", "Saved analyses per algorithm",
                      [algorithm_hex(k) for k in df["key"]], "analyses")
    with right:
        st.markdown("#### Processing pipeline")
        steps = "".join(
            f'<div class="ns-step"><span class="ns-step-title">{title}</span>'
            f'<span class="ns-step-body">{body}</span></div>'
            for title, body in PIPELINE
        )
        st.markdown(f'<div class="ns-steps">{steps}</div>', unsafe_allow_html=True)

    st.markdown("#### Available segmentation algorithms")
    cols = st.columns(len(ALGORITHMS))
    for col, (key, spec) in zip(cols, ALGORITHMS.items()):
        with col:
            panel(spec.label, spec.description, config.ALGORITHM_COLORS[key])


main()

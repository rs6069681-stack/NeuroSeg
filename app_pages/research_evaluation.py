"""Research Evaluation page: score segmentations against an annotated ground-truth mask."""

from __future__ import annotations

import hashlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from core.errors import NeuroSegError
from core.image_loader import load_ground_truth
from core.metrics import format_metric
from core.pipeline import ALGORITHMS, available_algorithms
from ui import state
from ui.components import _style, algorithm_hex, image_row, metric_cards, require, show_error
from ui.theme import page_header
from ui.workflow import evaluate_current, run_comparison, sync_evaluation
from utils.image_utils import make_overlay, overlap_map

METRICS = ["Dice", "IoU", "Sensitivity", "Specificity"]


def _load_truth_widget() -> None:
    image = state.get(state.IMAGE)
    up = st.file_uploader(
        "Ground-truth mask for this exact image (PNG, JPG, TIFF or NIfTI). Any non-zero pixel counts as abnormal.",
        type=sorted({e.lstrip(".").split(".")[-1] for e in config.ALLOWED_EXTENSIONS} | {"nii.gz", "gz"}),
        key="upload_truth",
    )
    if up is None:
        return
    raw = up.getvalue()
    tag = (up.name, hashlib.sha256(raw).hexdigest(), image.source.file_hash, image.selection)
    if st.session_state.get("truth_tag") == tag:
        return
    try:
        truth = load_ground_truth(up.name, raw, image.selection, image.shape)
    except NeuroSegError as exc:
        show_error(exc)
        return
    st.session_state[state.TRUTH] = truth
    st.session_state["truth_tag"] = tag
    st.session_state["truth_name"] = up.name
    evaluate_current()


def _metric_cards(ev) -> None:
    metric_cards([
        ("Dice", format_metric(ev.dice)),
        ("IoU", format_metric(ev.iou)),
        ("Sensitivity", format_metric(ev.sensitivity)),
        ("Specificity", format_metric(ev.specificity),
         "inside brain region" if ev.specificity_region == "brain_mask" else "whole image"),
    ])
    st.caption(f"Pixel counts: TP {ev.tp:,} · FP {ev.fp:,} · FN {ev.fn:,} · TN {ev.tn:,}. "
               "'undefined' means the formula divides by zero (for example, an empty ground truth).")


def _metric_chart(summary: pd.DataFrame) -> None:
    fig = go.Figure()
    for _, row in summary.iterrows():
        values = [row.get(m) for m in METRICS]
        fig.add_trace(go.Bar(name=row["Algorithm"], x=METRICS, y=[v if pd.notna(v) else None for v in values],
                             marker_color=algorithm_hex(row["key"]),
                             text=[format_metric(v if pd.notna(v) else None) for v in values],
                             textposition="outside", cliponaxis=False))
    _style(fig, 340, "", "Score (0-1)")
    fig.update_layout(barmode="group", showlegend=True, title="Evaluation metrics by algorithm",
                      legend=dict(orientation="h", y=1.14, x=1, xanchor="right"))
    fig.update_yaxes(range=[0, 1.1])
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    page_header("Research Evaluation",
                "Quantitative accuracy against an expert-annotated mask: Dice, IoU, sensitivity and specificity.")
    if not require(state.IMAGE, "No image loaded yet.", "app_pages/upload.py", "Go to MRI Upload"):
        return
    image = state.get(state.IMAGE)

    with st.container(border=True):
        _load_truth_widget()
        truth = state.get(state.TRUTH)
        if truth is not None:
            c1, c2 = st.columns([3, 1])
            c1.success(f"Ground truth loaded: {st.session_state.get('truth_name', 'mask')} · "
                       f"{int(truth.sum()):,} abnormal pixels", icon=":material/check_circle:")
            if c2.button("Remove ground truth", icon=":material/delete:"):
                for k in (state.TRUTH, "truth_tag", "truth_name"):
                    st.session_state.pop(k, None)
                for res in ([state.get(state.ANALYSIS)] +
                            list(getattr(state.get(state.COMPARISON), "results", {}).values())):
                    if res is not None:
                        res.evaluation = None
                        res.truth_name = None
                sync_evaluation(state.get(state.ANALYSIS))
                comp = state.get(state.COMPARISON)
                if comp is not None:
                    from core.comparison_engine import summarise
                    comp.summary = summarise(comp.results)
                st.rerun()

    if truth is None:
        st.warning(f"**Quantitative segmentation accuracy cannot be calculated.** {config.NO_GROUND_TRUTH_TEXT} "
                   "Upload the annotated mask that belongs to this image to compute Dice, IoU, sensitivity and "
                   "specificity. NeuroSeg never estimates accuracy without one.", icon=":material/info:")
        return

    if not truth.any():
        st.info("This ground-truth mask is empty (no abnormality annotated). Dice, IoU and sensitivity are "
                "undefined for it; only false positives and specificity are meaningful.")

    with st.expander("Metric definitions", expanded=False):
        st.latex(r"\text{Dice}=\frac{2TP}{2TP+FP+FN}\quad \text{IoU}=\frac{TP}{TP+FP+FN}\quad "
                 r"\text{Sensitivity}=\frac{TP}{TP+FN}\quad \text{Specificity}=\frac{TN}{TN+FP}")
        st.caption("TP, FP and FN are counted over the whole image. TN and specificity are counted inside the "
                   "brain region, because the large black background would otherwise push specificity close to 1 "
                   "for any method.")

    # ----- single analysis -----
    analysis = state.get(state.ANALYSIS)
    st.markdown("#### Latest segmentation run")
    if analysis is None:
        st.caption("No single run yet. Use the Segmentation page, or score all algorithms below.")
    else:
        if analysis.evaluation is None:
            evaluate_current()
        seg = analysis.segmentation
        st.caption(f"{ALGORITHMS[seg.algorithm].label}")
        _metric_cards(analysis.evaluation)
        image_row([
            (make_overlay(image.pixels, truth, (76, 175, 80), 0.45), "Ground truth"),
            (make_overlay(image.pixels, seg.refined_mask, config.ALGORITHM_COLORS[seg.algorithm], 0.45), "Segmentation"),
            (overlap_map(seg.refined_mask, truth, image.pixels), "Agreement: TP green · FP red · FN blue"),
        ])

    # ----- comparison -----
    st.markdown("#### All algorithms")
    if st.button("Score all available algorithms on this image", icon=":material/fact_check:"):
        try:
            with st.spinner("Running all algorithms..."):
                run_comparison(available_algorithms())
        except NeuroSegError as exc:
            show_error(exc)
    comparison = state.get(state.COMPARISON)
    if comparison is not None:
        if "Dice" not in comparison.summary.columns:
            evaluate_current()
        summary = comparison.summary
        table = summary[["Algorithm"] + METRICS + ["Regions", "Time (ms)"]].copy()
        for m in METRICS:
            table[m] = table[m].map(lambda v: format_metric(v if pd.notna(v) else None))
        st.dataframe(table, hide_index=True, width="stretch")
        _metric_chart(summary)
        st.download_button("Download metrics (CSV)", summary.drop(columns=["key"]).to_csv(index=False).encode("utf-8"),
                           file_name="neuroseg_evaluation.csv", mime="text/csv", icon=":material/download:")
        st.caption("These scores apply to this single image only. For results that generalise, run "
                   "scripts/batch_evaluate.py over a whole annotated dataset.")


main()

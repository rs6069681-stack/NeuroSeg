"""Report Generation page: build and download a PDF of the current analysis."""

from __future__ import annotations

import streamlit as st

from core.pipeline import ALGORITHMS
from ui import state
from ui.components import disclaimer, metric_cards, require, show_error
from ui.theme import page_header
from ui.workflow import generate_report


def main() -> None:
    page_header("Report Generation",
                "A PDF with the images, algorithm, parameters, region measurements, evaluation and limitations.")
    if not require(state.ANALYSIS, "Run a segmentation first; the report describes the latest run.",
                   "app_pages/segmentation.py", "Go to Segmentation"):
        return
    analysis = state.get(state.ANALYSIS)
    comparison = state.get(state.COMPARISON)
    seg = analysis.segmentation

    metric_cards([
        ("Image", analysis.image.source.file_name, analysis.image.selection.describe()),
        ("Algorithm", ALGORITHMS[seg.algorithm].label),
        ("Candidate regions", str(len(analysis.regions))),
        ("Ground truth", "Included" if analysis.evaluation is not None else "Not provided",
         "metrics will be reported" if analysis.evaluation is not None else "report states accuracy was not measured"),
    ])

    with st.container(border=True):
        st.markdown("**The report will contain**")
        st.markdown(
            "1. Image details (file, format, slice, size, pixel spacing, checksum)\n"
            "2. Original, preprocessed, brain-region and candidate-overlay images\n"
            "3. Every preprocessing, segmentation, refinement and filter parameter used, and the processing time\n"
            "4. Measurements of each candidate region\n"
            "5. Algorithm comparison (optional, below)\n"
            "6. Dice, IoU, sensitivity and specificity, or a statement that no ground truth was provided\n"
            "7. Limitations and the research-prototype disclaimer"
        )
        include = st.checkbox(
            "Include the algorithm comparison", value=comparison is not None, disabled=comparison is None,
            help="Available after running Algorithm Comparison on this image.")
        st.caption("Generating a report also saves the analysis to the history database if it is not saved yet.")
        go = st.button("Generate PDF report", type="primary", icon=":material/picture_as_pdf:")

    if go:
        try:
            with st.spinner("Building the PDF..."):
                path = generate_report(analysis, include and comparison is not None)
            st.session_state["last_report"] = (analysis.saved_id, str(path))
        except Exception as exc:
            show_error(exc)

    last = st.session_state.get("last_report")
    if last and last[0] == analysis.saved_id:
        from pathlib import Path

        path = Path(last[1])
        if path.exists():
            st.success(f"Report saved as {path.name} (analysis #{analysis.saved_id}).", icon=":material/check_circle:")
            st.download_button("Download PDF", path.read_bytes(), file_name=path.name, mime="application/pdf",
                               icon=":material/download:", type="primary")
    disclaimer()


main()

"""
NeuroSeg - Streamlit entry point.

Run from the NeuroSeg folder with:   streamlit run app.py

This file only sets up the page, the theme, the shared session state and the
sidebar navigation. Each page lives in app_pages/ and all image processing
lives in core/.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

# Make the project root importable however Streamlit was started.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.pipeline import ALGORITHMS  # noqa: E402
from ui import state  # noqa: E402
from ui.theme import apply_css, logo_path, mode_picker  # noqa: E402

st.set_page_config(
    page_title="NeuroSeg",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)
config.ensure_dirs()
state.init()
apply_css()

P = "app_pages/"
pages = {
    "Overview": [
        st.Page(P + "landing.py", title="Welcome", icon="👋", default=True),
        st.Page(P + "dashboard.py", title="Home Dashboard", icon="🏠"),
    ],
    "Workflow": [
        st.Page(P + "upload.py", title="MRI Upload", icon="📤"),
        st.Page(P + "preprocessing.py", title="Preprocessing", icon="🎛️"),
        st.Page(P + "segmentation.py", title="Segmentation", icon="🧠"),
        st.Page(P + "region_analysis.py", title="Region Analysis", icon="📏"),
    ],
    "Research": [
        st.Page(P + "algorithm_comparison.py", title="Algorithm Comparison", icon="⚖️"),
        st.Page(P + "research_evaluation.py", title="Research Evaluation", icon="🔬"),
    ],
    "Records": [
        st.Page(P + "report_generation.py", title="Report Generation", icon="📄"),
        st.Page(P + "history.py", title="Analysis History", icon="🗂️"),
    ],
}

st.logo(logo_path(), size="large")

nav = st.navigation(pages, position="sidebar")


def _sidebar_status() -> None:
    """Short summary of the current work, under the navigation."""
    image = state.get(state.IMAGE)
    analysis = state.get(state.ANALYSIS)
    lines = []
    if image is not None:
        h, w = image.shape
        lines.append(f"<b>Image</b> {html.escape(image.source.file_name)}")
        lines.append(f"{w}×{h} px · {html.escape(image.selection.describe())}")
    else:
        lines.append("<b>Image</b> none loaded")
    if analysis is not None:
        algo = ALGORITHMS[analysis.segmentation.algorithm].label
        lines.append(f"<b>Last run</b> {html.escape(algo)}, {len(analysis.regions)} candidate region(s)")
    if state.get(state.TRUTH) is not None:
        lines.append("<b>Ground truth</b> loaded")
    st.sidebar.markdown(
        '<div class="ns-sidebar-guide"><div class="ns-guide-title">How to use</div>'
        '<ol><li>Upload an MRI image</li><li>Adjust preprocessing</li><li>Run segmentation</li>'
        '<li>Review candidate regions</li><li>Save, then make a PDF report</li></ol></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(f'<div class="ns-sidebar-status">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        f'<div class="ns-sidebar-disclaimer">{html.escape(config.DISCLAIMER_TEXT)}</div>',
        unsafe_allow_html=True,
    )


mode_picker()
nav.run()
# Drawn after the page so it reflects what the page just did.
_sidebar_status()

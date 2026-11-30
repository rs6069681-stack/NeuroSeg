"""
Interface tests with Streamlit's AppTest: every page must render without an
exception, both empty and during a full workflow (upload is simulated by
placing a decoded image in session state, since AppTest cannot upload files).
"""

from __future__ import annotations

from pathlib import Path

from core.pipeline import available_algorithms
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from core.image_loader import extract_slice, load_source
from utils.image_utils import encode_png

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["landing", "dashboard", "upload", "preprocessing", "segmentation", "region_analysis",
         "algorithm_comparison", "research_evaluation", "report_generation", "history"]


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """Point the database and output folders at a temporary directory."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def _app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    return at


def _open(at: AppTest, page: str) -> AppTest:
    at.switch_page(f"app_pages/{page}.py")
    at.run()
    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_empty(page):
    _open(_app(), page)


def _button(at: AppTest, text: str):
    matches = [b for b in at.button if text in b.label]
    assert matches, f"No button containing '{text}'. Buttons: {[b.label for b in at.button]}"
    return matches[0]


def test_full_workflow(phantom):
    at = _app()
    raw = encode_png(phantom["image"])
    src = load_source("phantom.png", raw)
    at.session_state["source"] = src
    at.session_state["source_raw"] = raw
    at.session_state["image"] = extract_slice(src)

    _open(at, "preprocessing")
    assert at.session_state["preprocessed"] is not None

    _open(at, "segmentation")
    _button(at, "Run segmentation").click().run()
    assert not at.exception
    analysis = at.session_state["analysis"]
    assert analysis.regions, "the phantom lesion should give a candidate region"
    _button(at, "Save analysis").click().run()
    assert not at.exception
    assert at.session_state["analysis"].saved_id == 1

    _open(at, "region_analysis")
    _open(at, "algorithm_comparison")
    _button(at, "Run comparison").click().run()
    assert not at.exception
    assert len(at.session_state["comparison"].results) == len(available_algorithms())

    # Ground truth is normally uploaded; here it is placed in session state.
    at.session_state["truth"] = phantom["lesion"]
    at.session_state["truth_name"] = "phantom_mask.png"
    _open(at, "research_evaluation")
    assert at.session_state["analysis"].evaluation is not None

    _open(at, "report_generation")
    _button(at, "Generate PDF report").click().run()
    assert not at.exception
    reports = list((config.REPORT_DIR).glob("*.pdf"))
    assert len(reports) == 1 and reports[0].read_bytes().startswith(b"%PDF")

    _open(at, "history")
    _open(at, "dashboard")

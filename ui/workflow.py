"""
Glue between the pages and the pipeline.

Pages call these helpers instead of the pipeline directly, so that cached
results are reused and stale results are cleared in one consistent way.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from core.comparison_engine import ComparisonResult, compare_algorithms
from core.models import AnalysisResult
from core.pipeline import ALGORITHMS, preprocess_and_mask, run_analysis
from ui import state


def ensure_preprocessed() -> dict | None:
    """
    Return stages 2-3 for the current image, recomputing them only when the
    image or a preprocessing / brain-extraction parameter has changed.
    Raises NeuroSegError (e.g. BrainMaskError) for the page to display.
    """
    sig = state.preprocessing_signature()
    cached = state.get(state.PREPROCESSED)
    if cached is not None and cached["signature"] == sig:
        return cached
    image = state.get(state.IMAGE)
    if image is None:
        return None
    # Inputs changed: anything computed from the old preprocessing is now stale.
    state.clear_from(state.PREPROCESSED)
    pre, roi, steps, timing = preprocess_and_mask(image, state.pipeline_config())
    result = {"signature": sig, "pre": pre, "roi": roi, "steps": steps, "timing": timing}
    st.session_state[state.PREPROCESSED] = result
    return result


def _shared(result: dict) -> tuple:
    return result["pre"], result["roi"], result["steps"], result["timing"]


def run_single(algorithm: str) -> AnalysisResult:
    """Run stages 4-7 for one algorithm with the current widget settings."""
    pre = ensure_preprocessed()
    image = state.get(state.IMAGE)
    cfg = state.pipeline_config(algorithm)
    analysis = run_analysis(image, cfg, truth=state.get(state.TRUTH), pre_and_roi=_shared(pre))
    if analysis.evaluation is not None:
        analysis.truth_name = st.session_state.get("truth_name")
    st.session_state[state.ANALYSIS] = analysis
    _record(analysis)
    return analysis


def run_comparison(algorithms: list[str]) -> ComparisonResult:
    """All selected algorithms, each with its own current parameters."""
    pre = ensure_preprocessed()
    image = state.get(state.IMAGE)
    base = state.pipeline_config()
    chosen = {name: state.params(name) for name in algorithms}
    # compare_algorithms recomputes stages 2-3 once; the result is identical to
    # the cached one because it uses the same parameters.
    result = compare_algorithms(image, base, chosen, truth=state.get(state.TRUTH))
    st.session_state[state.COMPARISON] = result
    return result


def _record(analysis: AnalysisResult) -> None:
    """Keep a short in-memory log for the dashboard (this browser session only)."""
    history = st.session_state.setdefault(state.HISTORY, [])
    history.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Image": analysis.image.source.file_name,
        "Slice": analysis.image.selection.describe(),
        "Algorithm": ALGORITHMS[analysis.segmentation.algorithm].label,
        "Regions": len(analysis.regions),
        "Time (ms)": analysis.segmentation.timing_ms["total_ms"],
    })
    del history[50:]


def evaluate_current() -> None:
    """Re-score the stored analysis and comparison against the stored truth."""
    from core.comparison_engine import summarise
    from core.metrics import evaluate

    truth = state.get(state.TRUTH)
    if truth is None:
        return
    analysis = state.get(state.ANALYSIS)
    if analysis is not None:
        analysis.evaluation = evaluate(analysis.segmentation.refined_mask, truth, analysis.brain_mask)
        analysis.truth_name = st.session_state.get("truth_name")
        sync_evaluation(analysis)
    comparison = state.get(state.COMPARISON)
    if comparison is not None:
        for res in comparison.results.values():
            res.evaluation = evaluate(res.segmentation.refined_mask, truth, res.brain_mask)
        comparison.summary = summarise(comparison.results)


# ---------------------------------------------------------------------------
# Database and reports (Phase 5)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_db():
    """One DatabaseManager per app process (it opens a short connection per call)."""
    from database.db_manager import DatabaseManager

    return DatabaseManager()


def save_current(analysis: AnalysisResult) -> int:
    """Save an analysis (and its original upload) once; returns its id."""
    if analysis.saved_id is not None and get_db().get_analysis(analysis.saved_id) is not None:
        return analysis.saved_id
    analysis.saved_id = None  # the record was deleted from history; save it again
    return get_db().save_analysis(analysis, st.session_state.get(state.SOURCE_RAW))


def sync_evaluation(analysis: AnalysisResult | None) -> None:
    """Keep the stored evaluation of a saved analysis in line with the session."""
    if analysis is None or analysis.saved_id is None:
        return
    db = get_db()
    if analysis.evaluation is not None:
        db.save_evaluation(analysis.saved_id, analysis.evaluation, analysis.truth_name)
    else:
        db.delete_evaluation(analysis.saved_id)


def generate_report(analysis: AnalysisResult, include_comparison: bool) -> "Path":
    """Save the analysis if needed, build its PDF and record the path."""
    from pathlib import Path  # noqa: F401  (type only)

    import config
    from reporting.pdf_generator import build_report

    analysis_id = save_current(analysis)
    sync_evaluation(analysis)
    comparison = state.get(state.COMPARISON) if include_comparison else None
    out = config.REPORT_DIR / f"neuroseg_report_{analysis_id}_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    db = get_db()
    old = db.get_analysis(analysis_id)["analysis"].get("report_path")
    build_report(analysis, out, comparison)
    db.set_report_path(analysis_id, out)
    old_path = db.resolve(old)
    if old_path is not None and old_path.exists() and old_path != out:
        old_path.unlink()  # keep only the latest report of each analysis
    return out

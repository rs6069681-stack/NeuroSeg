"""Tests for reporting/pdf_generator.py."""

from __future__ import annotations

from core.comparison_engine import compare_algorithms
from core.image_loader import extract_slice, load_source
from core.pipeline import PipelineConfig, run_analysis
from reporting.pdf_generator import build_report
from utils.image_utils import encode_png


def _image(phantom):
    return extract_slice(load_source("phantom.png", encode_png(phantom["image"])))


def test_report_without_ground_truth(tmp_path, phantom):
    res = run_analysis(_image(phantom), PipelineConfig(timing_repeats=1))
    out = build_report(res, tmp_path / "r.pdf")
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 10_000


def test_report_with_comparison_and_ground_truth(tmp_path, phantom):
    image = _image(phantom)
    cmp = compare_algorithms(image, PipelineConfig(timing_repeats=1), truth=phantom["lesion"])
    res = cmp.results["watershed"]
    res.truth_name = "mask.png"
    out = build_report(res, tmp_path / "sub" / "r.pdf", cmp)
    assert out.exists() and out.read_bytes().startswith(b"%PDF")

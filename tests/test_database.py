"""Tests for database/db_manager.py, using a temporary folder."""

from __future__ import annotations

import pytest

from core.image_loader import extract_slice, load_source
from core.pipeline import PipelineConfig, run_analysis
from database.db_manager import DatabaseManager
from utils.image_utils import encode_png


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "test.db", tmp_path / "data")


@pytest.fixture
def analysis(phantom):
    raw = encode_png(phantom["image"])
    image = extract_slice(load_source("phantom.png", raw))
    res = run_analysis(image, PipelineConfig(timing_repeats=1), truth=phantom["lesion"])
    res.truth_name = "phantom_mask.png"
    return res, raw


def test_save_and_get_round_trip(db, analysis):
    res, raw = analysis
    aid = db.save_analysis(res, raw)
    assert res.saved_id == aid
    rec = db.get_analysis(aid)
    a = rec["analysis"]
    assert a["file_name"] == "phantom.png"
    assert a["region_count"] == len(res.regions)
    assert len(rec["regions"]) == len(res.regions)
    assert rec["evaluation"]["dice"] == pytest.approx(res.evaluation.dice)
    assert a["config_json"]["algorithm"] == "otsu"
    for key in ("original_path", "preprocessed_path", "brain_mask_path", "mask_path", "overlay_path"):
        assert db.resolve(a[key]).exists(), key


def test_list_filter_and_stats(db, analysis):
    res, raw = analysis
    db.save_analysis(res, raw)
    db.save_analysis(res, raw)
    assert len(db.list_analyses()) == 2
    assert len(db.list_analyses(algorithm="watershed")) == 0
    assert len(db.list_analyses(search="phant")) == 2
    s = db.stats()
    assert s["analyses"] == 2 and s["files"] == 1 and s["evaluated"] == 2


def test_delete_cascades_and_keeps_shared_upload(db, analysis):
    res, raw = analysis
    first = db.save_analysis(res, raw)
    second = db.save_analysis(res, raw)
    rec = db.get_analysis(first)
    original = db.resolve(rec["analysis"]["original_path"])
    folder = db.resolve(rec["analysis"]["mask_path"]).parent

    assert db.delete_analysis(first)
    assert db.get_analysis(first) is None
    assert not folder.exists()
    assert original.exists()  # still used by the second analysis
    with db._connect() as con:
        assert con.execute("SELECT COUNT(*) FROM regions WHERE analysis_id=?", (first,)).fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM evaluations WHERE analysis_id=?", (first,)).fetchone()[0] == 0

    assert db.delete_analysis(second)
    assert not original.exists()  # last user gone, upload removed
    assert db.delete_analysis(999) is False


def test_evaluation_upsert(db, analysis):
    res, raw = analysis
    ev = res.evaluation
    res.evaluation = None
    aid = db.save_analysis(res, raw)
    assert db.get_analysis(aid)["evaluation"] is None
    db.save_evaluation(aid, ev, "mask.png")
    db.save_evaluation(aid, ev, "mask2.png")
    assert db.get_analysis(aid)["evaluation"]["truth_name"] == "mask2.png"

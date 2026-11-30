"""
SQLite storage for analysis history.

Each saved analysis writes:
    data/uploads/<sha256><ext>              original upload, stored once per file
    data/processed/<id>/preprocessed.png    preprocessed image
    data/processed/<id>/brain_mask.png      brain region
    data/processed/<id>/mask.png            final candidate mask
    data/processed/<id>/overlay.png         candidates drawn on the image
plus one row in `analyses`, one row per region in `regions` and, if a
ground-truth mask was used, one row in `evaluations`.

Every query uses ? placeholders (never string formatting) and every write
runs in a single transaction, so a failed save leaves nothing half-written.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

import pandas as pd

import config
from core.models import AnalysisResult, EvaluationResult
from utils.image_utils import draw_regions, encode_png

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DatabaseManager:
    def __init__(self, db_path: Path | None = None, data_dir: Path | None = None) -> None:
        self.db_path = Path(db_path or config.DB_PATH)
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.upload_dir = self.data_dir / "uploads"
        self.processed_dir = self.data_dir / "processed"
        self.report_dir = self.data_dir / "reports"
        for d in (self.data_dir, self.upload_dir, self.processed_dir, self.report_dir):
            d.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Connection and paths
    # ------------------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A short-lived connection per operation (safe with Streamlit's threads)."""
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _rel(self, path: Path) -> str:
        """Store paths relative to data/, with forward slashes on every OS."""
        return path.relative_to(self.data_dir).as_posix()

    def resolve(self, rel_path: str | None) -> Path | None:
        """Absolute path of a stored relative path (None if missing)."""
        if not rel_path:
            return None
        return self.data_dir / Path(rel_path)

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def save_analysis(
        self,
        result: AnalysisResult,
        original_bytes: bytes | None = None,
        overlay_color: tuple[int, int, int] | None = None,
    ) -> int:
        """Save files and rows for one analysis. Returns the new analysis id."""
        image = result.image
        src = image.source
        seg = result.segmentation
        sel = image.selection
        h, w = image.shape
        color = overlay_color or config.ALGORITHM_COLORS.get(seg.algorithm, (79, 195, 247))
        folder: Path | None = None

        with self._connect() as con:
            cur = con.execute(
                """INSERT INTO analyses (
                       created_at, file_name, file_hash, file_format, selection, selection_json,
                       width_px, height_px, pixel_spacing_mm, preprocessing_steps,
                       brain_mask_enabled, brain_area_px, algorithm, algorithm_params, config_json,
                       threshold_used, region_count, total_area_px, processing_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    _now(), src.file_name, src.file_hash, src.file_format, sel.describe(),
                    json.dumps({"axis": sel.axis, "index": sel.index,
                                "volume_index": sel.volume_index, "channel": sel.channel}),
                    w, h,
                    json.dumps(list(image.pixel_spacing_mm)) if image.pixel_spacing_mm else None,
                    json.dumps(result.preprocessing_steps),
                    int(result.brain_mask_enabled), int(result.brain_mask.sum()),
                    seg.algorithm, json.dumps(seg.params), json.dumps(result.config),
                    seg.threshold_used, len(result.regions),
                    int(sum(r.area_px for r in result.regions)), float(seg.timing_ms["total_ms"]),
                ),
            )
            analysis_id = int(cur.lastrowid)
            try:
                # Files are written inside the transaction: if anything fails,
                # the row is rolled back and the folder removed.
                folder = self.processed_dir / str(analysis_id)
                folder.mkdir(parents=True, exist_ok=True)
                files = {
                    "preprocessed_path": (folder / "preprocessed.png", encode_png(result.preprocessed)),
                    "brain_mask_path": (folder / "brain_mask.png", encode_png(result.brain_mask)),
                    "mask_path": (folder / "mask.png", encode_png(seg.refined_mask)),
                    "overlay_path": (folder / "overlay.png",
                                     encode_png(draw_regions(result.preprocessed, result.regions, color))),
                }
                for path, data in files.values():
                    path.write_bytes(data)

                original_rel = None
                if original_bytes is not None:
                    ext = ".nii.gz" if src.file_name.lower().endswith(".nii.gz") else Path(src.file_name).suffix.lower()
                    original = self.upload_dir / f"{src.file_hash}{ext}"
                    if not original.exists():
                        original.write_bytes(original_bytes)
                    original_rel = self._rel(original)

                con.execute(
                    """UPDATE analyses SET original_path=?, preprocessed_path=?, brain_mask_path=?,
                       mask_path=?, overlay_path=? WHERE id=?""",
                    (original_rel, *(self._rel(p) for p, _ in files.values()), analysis_id),
                )
                con.executemany(
                    """INSERT INTO regions (analysis_id, label, area_px, area_mm2, perimeter_px,
                           centroid_x, centroid_y, bbox_x, bbox_y, bbox_w, bbox_h, circularity,
                           solidity, eccentricity, extent, mean_intensity, contrast)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        (analysis_id, r.label, r.area_px, r.area_mm2, r.perimeter_px,
                         r.centroid_xy[0], r.centroid_xy[1], *r.bbox_xywh, r.circularity,
                         r.solidity, r.eccentricity, r.extent, r.mean_intensity, r.contrast)
                        for r in result.regions
                    ],
                )
                if result.evaluation is not None:
                    self._write_evaluation(con, analysis_id, result.evaluation, result.truth_name)
            except Exception:
                if folder is not None:
                    shutil.rmtree(folder, ignore_errors=True)
                raise

        result.saved_id = analysis_id
        return analysis_id

    @staticmethod
    def _write_evaluation(con: sqlite3.Connection, analysis_id: int, ev: EvaluationResult,
                          truth_name: str | None) -> None:
        con.execute(
            """INSERT INTO evaluations (analysis_id, truth_name, tp, fp, fn, tn, dice, iou,
                   sensitivity, specificity, specificity_region, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(analysis_id) DO UPDATE SET
                   truth_name=excluded.truth_name, tp=excluded.tp, fp=excluded.fp, fn=excluded.fn,
                   tn=excluded.tn, dice=excluded.dice, iou=excluded.iou,
                   sensitivity=excluded.sensitivity, specificity=excluded.specificity,
                   specificity_region=excluded.specificity_region, created_at=excluded.created_at""",
            (analysis_id, truth_name, ev.tp, ev.fp, ev.fn, ev.tn, ev.dice, ev.iou,
             ev.sensitivity, ev.specificity, ev.specificity_region, _now()),
        )

    def save_evaluation(self, analysis_id: int, ev: EvaluationResult, truth_name: str | None = None) -> None:
        """Add or replace the ground-truth evaluation of a saved analysis."""
        with self._connect() as con:
            self._write_evaluation(con, analysis_id, ev, truth_name)

    def delete_evaluation(self, analysis_id: int) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM evaluations WHERE analysis_id=?", (analysis_id,))

    def set_report_path(self, analysis_id: int, report_path: Path) -> None:
        with self._connect() as con:
            con.execute("UPDATE analyses SET report_path=? WHERE id=?", (self._rel(report_path), analysis_id))

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def list_analyses(self, limit: int = 200, algorithm: str | None = None,
                      search: str | None = None) -> pd.DataFrame:
        """Newest first. Optional filters: algorithm key, text in the file name."""
        query = """SELECT a.id, a.created_at, a.file_name, a.selection, a.algorithm, a.region_count,
                          a.total_area_px, a.processing_ms, e.dice, e.iou,
                          (a.report_path IS NOT NULL) AS has_report
                   FROM analyses a LEFT JOIN evaluations e ON e.analysis_id = a.id WHERE 1=1"""
        args: list = []
        if algorithm:
            query += " AND a.algorithm = ?"
            args.append(algorithm)
        if search:
            query += " AND a.file_name LIKE ?"
            args.append(f"%{search}%")
        query += " ORDER BY a.id DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as con:
            return pd.read_sql_query(query, con, params=args)

    def get_analysis(self, analysis_id: int) -> dict | None:
        """{'analysis': dict, 'regions': DataFrame, 'evaluation': dict | None} or None."""
        with self._connect() as con:
            row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
            if row is None:
                return None
            regions = pd.read_sql_query(
                "SELECT * FROM regions WHERE analysis_id=? ORDER BY label", con, params=[analysis_id])
            ev = con.execute("SELECT * FROM evaluations WHERE analysis_id=?", (analysis_id,)).fetchone()
        analysis = dict(row)
        for key in ("selection_json", "preprocessing_steps", "algorithm_params", "config_json", "pixel_spacing_mm"):
            if analysis.get(key):
                analysis[key] = json.loads(analysis[key])
        return {"analysis": analysis, "regions": regions, "evaluation": dict(ev) if ev else None}

    def stats(self) -> dict:
        """Totals for the dashboard."""
        with self._connect() as con:
            total = con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            images = con.execute("SELECT COUNT(DISTINCT file_hash || '|' || selection) FROM analyses").fetchone()[0]
            files = con.execute("SELECT COUNT(DISTINCT file_hash) FROM analyses").fetchone()[0]
            evaluated = con.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0]
            reports = con.execute("SELECT COUNT(*) FROM analyses WHERE report_path IS NOT NULL").fetchone()[0]
            per_algo = dict(con.execute("SELECT algorithm, COUNT(*) FROM analyses GROUP BY algorithm").fetchall())
        recent = self.list_analyses(limit=5)
        return {"analyses": total, "images": images, "files": files, "evaluated": evaluated,
                "reports": reports, "per_algorithm": per_algo, "recent": recent}

    # ------------------------------------------------------------------
    # Deleting
    # ------------------------------------------------------------------
    def delete_analysis(self, analysis_id: int, delete_files: bool = True) -> bool:
        """Delete one analysis (regions and evaluation cascade). Returns False if not found."""
        record = self.get_analysis(analysis_id)
        if record is None:
            return False
        a = record["analysis"]
        with self._connect() as con:
            con.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
            still_used = con.execute("SELECT COUNT(*) FROM analyses WHERE file_hash=?",
                                     (a["file_hash"],)).fetchone()[0]
        if delete_files:
            shutil.rmtree(self.processed_dir / str(analysis_id), ignore_errors=True)
            report = self.resolve(a.get("report_path"))
            if report and report.exists():
                report.unlink()
            original = self.resolve(a.get("original_path"))
            if original and original.exists() and still_used == 0:
                original.unlink()  # keep the upload while another analysis uses it
        return True

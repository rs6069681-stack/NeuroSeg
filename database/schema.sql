-- NeuroSeg analysis history (SQLite).
-- File paths are stored relative to the data/ folder so the project can be
-- moved to another folder or computer without breaking links.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS analyses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT    NOT NULL,             -- ISO 8601, local time
    file_name           TEXT    NOT NULL,
    file_hash           TEXT    NOT NULL,             -- sha256 of the uploaded file
    file_format         TEXT    NOT NULL,
    selection           TEXT    NOT NULL,             -- e.g. "axial slice 80" or "channel 1"
    selection_json      TEXT    NOT NULL,             -- axis, index, volume_index, channel
    width_px            INTEGER NOT NULL,
    height_px           INTEGER NOT NULL,
    pixel_spacing_mm    TEXT,                         -- JSON [row, col] or NULL
    preprocessing_steps TEXT    NOT NULL,             -- JSON list of steps applied
    brain_mask_enabled  INTEGER NOT NULL,
    brain_area_px       INTEGER NOT NULL,
    algorithm           TEXT    NOT NULL,
    algorithm_params    TEXT    NOT NULL,             -- JSON
    config_json         TEXT    NOT NULL,             -- full pipeline configuration, JSON
    threshold_used      REAL,
    region_count        INTEGER NOT NULL,
    total_area_px       INTEGER NOT NULL,
    processing_ms       REAL    NOT NULL,             -- segmentation + refinement, median
    original_path       TEXT,
    preprocessed_path   TEXT,
    brain_mask_path     TEXT,
    mask_path           TEXT,
    overlay_path        TEXT,
    report_path         TEXT
);

CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses (created_at);
CREATE INDEX IF NOT EXISTS idx_analyses_algorithm ON analyses (algorithm);
CREATE INDEX IF NOT EXISTS idx_analyses_hash ON analyses (file_hash);

CREATE TABLE IF NOT EXISTS regions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id     INTEGER NOT NULL REFERENCES analyses (id) ON DELETE CASCADE,
    label           INTEGER NOT NULL,
    area_px         INTEGER NOT NULL,
    area_mm2        REAL,
    perimeter_px    REAL    NOT NULL,
    centroid_x      REAL    NOT NULL,
    centroid_y      REAL    NOT NULL,
    bbox_x          INTEGER NOT NULL,
    bbox_y          INTEGER NOT NULL,
    bbox_w          INTEGER NOT NULL,
    bbox_h          INTEGER NOT NULL,
    circularity     REAL    NOT NULL,
    solidity        REAL    NOT NULL,
    eccentricity    REAL    NOT NULL,
    extent          REAL    NOT NULL,
    mean_intensity  REAL    NOT NULL,
    contrast        REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_regions_analysis ON regions (analysis_id);

-- At most one ground-truth evaluation per analysis.
CREATE TABLE IF NOT EXISTS evaluations (
    analysis_id         INTEGER PRIMARY KEY REFERENCES analyses (id) ON DELETE CASCADE,
    truth_name          TEXT,
    tp                  INTEGER NOT NULL,
    fp                  INTEGER NOT NULL,
    fn                  INTEGER NOT NULL,
    tn                  INTEGER NOT NULL,
    dice                REAL,          -- NULL = undefined
    iou                 REAL,
    sensitivity         REAL,
    specificity         REAL,
    specificity_region  TEXT    NOT NULL,
    created_at          TEXT    NOT NULL
);

"""
Central configuration for NeuroSeg.

All file-system paths, allowed formats, limits and default algorithm
parameters live here, so that every other module reads the same values.
Paths are built with pathlib, which handles Windows back-slashes for us.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOAD_DIR: Path = DATA_DIR / "uploads"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORT_DIR: Path = DATA_DIR / "reports"
DB_PATH: Path = DATA_DIR / "neuroseg.db"
ASSETS_DIR: Path = BASE_DIR / "assets"
# Optional AI (U-Net) weights: put the trained model.pth in this folder.
MODELS_DIR: Path = BASE_DIR / "models"
UNET_MODEL_FILES: tuple[str, ...] = ("model.pth", "unet_lgg.pth")


def ensure_dirs() -> None:
    """Create the data folders if they do not exist yet."""
    for folder in (DATA_DIR, UPLOAD_DIR, PROCESSED_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------
# Maps a file extension to the internal format name used by the loader.
ALLOWED_EXTENSIONS: dict[str, str] = {
    ".png": "png",
    ".jpg": "jpg",
    ".jpeg": "jpg",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".nii": "nifti",
    ".nii.gz": "nifti",
}
MAX_UPLOAD_MB: int = 200  # matches Streamlit's default upload limit

# ---------------------------------------------------------------------------
# Text shown everywhere a result is shown
# ---------------------------------------------------------------------------
DISCLAIMER_TEXT: str = (
    "Academic research prototype. Not a medical device. "
    "Not for diagnosis or clinical decisions."
)
NO_GROUND_TRUTH_TEXT: str = (
    "No ground-truth mask was provided, so segmentation accuracy was not measured."
)

# ---------------------------------------------------------------------------
# Algorithm display names and colours (RGB), used by the UI and the PDF
# ---------------------------------------------------------------------------
ALGORITHM_LABELS: dict[str, str] = {
    "global": "Global threshold",
    "adaptive": "Adaptive threshold",
    "otsu": "Otsu threshold",
    "watershed": "Marker-controlled watershed",
    "unet": "AI (U-Net)",
}
CLASSICAL_ALGORITHMS: tuple[str, ...] = ("global", "adaptive", "otsu", "watershed")
# Reported by the author for their own training run; shown with its caveat.
UNET_REPORTED_RESULT: str = (
    "U-Net (ResNet-34 encoder) trained by the project author on the Kaggle LGG Segmentation "
    "dataset: Dice 0.747 on tumour-containing FLAIR slices of 20 held-out patients. "
    "This is the author's own validation figure on that dataset, not a clinical accuracy, "
    "and it does not transfer to other scanners, sequences or image types."
)
ALGORITHM_COLORS: dict[str, tuple[int, int, int]] = {
    "global": (255, 179, 71),     # amber
    "adaptive": (186, 104, 200),  # violet
    "otsu": (79, 195, 247),       # soft blue
    "watershed": (129, 199, 132), # green
    "unet": (229, 115, 115),      # coral red
}

# ---------------------------------------------------------------------------
# Default parameters (read by the parameter dataclasses)
# ---------------------------------------------------------------------------
DEFAULTS: dict[str, dict] = {
    "preprocess": {
        "median_enabled": True,
        "median_ksize": 3,
        "gaussian_enabled": True,
        "gaussian_ksize": 5,
        "gaussian_sigma": 1.0,
        "stretch_enabled": False,
        "stretch_low_pct": 1.0,
        "stretch_high_pct": 99.0,
        "clahe_enabled": True,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid": 8,
        "normalize_enabled": True,
    },
    "brain_mask": {
        "smooth_sigma": 2.0,
        "erode_radius": 5,
        "min_fraction": 0.05,
    },
    "global": {"threshold": 170, "polarity": "bright"},
    "otsu": {"polarity": "bright"},
    "adaptive": {"method": "gaussian", "block_size": 51, "c": -10.0, "polarity": "bright"},
    "watershed": {
        "polarity": "bright",
        "fg_fraction": 0.5,
        "bg_dilate_radius": 3,
    },
    "morphology": {
        "open_enabled": True,
        "open_radius": 2,
        "close_enabled": True,
        "close_radius": 3,
        "fill_enabled": True,
        "remove_small_enabled": True,
        "min_area_px": 50,
    },
    "region_filter": {
        "min_area_px": 50,
        "max_brain_fraction": 0.5,
        "rank_by": "area",
    },
    "timing_repeats": 5,
}

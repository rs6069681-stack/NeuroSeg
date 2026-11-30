"""
Build the MRI images shown on the landing page, using NeuroSeg's own pipeline.

Source image: the MNI ICBM152 2009a T1 template (an averaged, anonymous atlas
brain, not a patient), as bundled with the nilearn package. Run once from the
NeuroSeg folder; the images are saved to assets/landing/ and the app only reads
those files, so nilearn is NOT a runtime requirement.

    pip install nilearn
    python scripts/make_landing_assets.py

What is real and what is added for demonstration (also stated on the page):
  * MRI slices, preprocessing stages, brain mask: real NeuroSeg outputs on the template
    (the template is already skull-stripped, so the mask stage shows the mask outline).
  * Noise: the template is noise-free, so Gaussian + salt-and-pepper noise is added
    to the processing-demo slice to show what noise removal does.
  * Segmentation and metrics: run on NeuroSeg's synthetic test phantom (one bright
    elliptical region with a known true mask), not on the template. These are not
    research results.

Template copyright (C) 1993-2009 Louis Collins, McConnell Brain Imaging Centre,
Montreal Neurological Institute, McGill University (permissive licence; see
https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core import brain_mask as bm  # noqa: E402
from core.image_loader import extract_slice, load_source  # noqa: E402
from core.models import SliceSelection, WorkingImage  # noqa: E402
from core.pipeline import ALGORITHMS, CLASSICAL, PipelineConfig, preprocess_and_mask, run_analysis  # noqa: E402
from core.preprocessing_engine import PreprocessParams, clahe, contrast_stretch, gaussian_filter, median_filter  # noqa: E402

OUT = ROOT / "assets" / "landing"
SIZE = 320
RNG = np.random.default_rng(7)


def template_path() -> Path:
    import nilearn

    p = Path(nilearn.__file__).parent / "datasets" / "data" / "mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
    if not p.exists():
        raise SystemExit(f"MNI template not found at {p}")
    return p


def to_png(img: np.ndarray, name: str, size: int = SIZE) -> None:
    """Save a float [0,1] gray image or uint8 RGB image as a square JPEG (dark padding)."""
    a = img
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    h, w = a.shape[:2]
    s = max(h, w)
    pad = np.zeros((s, s) + a.shape[2:], dtype=np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    pad = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)
    if pad.ndim == 3:
        pad = cv2.cvtColor(pad, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(OUT / f"{name}.jpg"), pad, [cv2.IMWRITE_JPEG_QUALITY, 86])


def overlay(gray: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int], fill: float = 0.55, width: int = 1) -> np.ndarray:
    base = cv2.cvtColor((np.clip(gray, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB).astype(np.float32)
    col = np.array(rgb, np.float32)
    base[mask] = base[mask] * (1 - fill) + col * fill
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = base.astype(np.uint8)
    cv2.drawContours(out, cnts, -1, tuple(int(c) for c in rgb), width)
    return out


def make_phantom(size: int = 256, noise: float = 0.03, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Head-like phantom: skull ring, dark gap, flat brain, one bright elliptical lesion."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    r = np.hypot(yy - c, xx - c)
    img = np.zeros((size, size), dtype=np.float32)
    img[(r >= 108) & (r < 118)] = 0.9
    img[(r >= 100) & (r < 108)] = 0.05
    img[r < 100] = 0.45
    lesion = ((yy - (c - 30)) / 18) ** 2 + ((xx - (c + 35)) / 24) ** 2 <= 1.0
    img[lesion] = 0.85
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    img[r >= 118] = 0.0
    return np.clip(img, 0, 1).astype(np.float32), lesion


def oriented(img: np.ndarray) -> np.ndarray:
    """NIfTI arrays are (x, y) with y up; rotate for a radiological-looking display."""
    return np.rot90(img)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = load_source("mni_icbm152_t1.nii.gz", template_path().read_bytes())
    nx, ny, nz = src.data.shape[:3]
    info: dict = {"source": "MNI ICBM152 2009a T1 template (nilearn)", "shape": [nx, ny, nz]}

    # 1. Axial "layers" for the Explore section and the floating slices.
    layers = []
    for i, frac in enumerate([0.30, 0.40, 0.48, 0.56, 0.64, 0.74]):
        z = int(nz * frac)
        w = extract_slice(src, SliceSelection(axis=2, index=z))
        to_png(oriented(w.pixels), f"axial_{i}")
        layers.append(z)
    info["axial_slices"] = layers
    to_png(oriented(extract_slice(src, SliceSelection(axis=0, index=nx // 2 + 8)).pixels), "sagittal")
    to_png(oriented(extract_slice(src, SliceSelection(axis=1, index=int(ny * 0.55))).pixels), "coronal")

    # 2. Processing stages on one axial slice (with demonstration noise added).
    z = int(nz * 0.52)
    work = extract_slice(src, SliceSelection(axis=2, index=z))
    clean = oriented(work.pixels).astype(np.float32).copy()
    noisy = np.clip(clean + RNG.normal(0, 0.06, clean.shape).astype(np.float32), 0, 1)
    sp = RNG.random(clean.shape)
    noisy[sp < 0.012] = 0.0
    noisy[sp > 0.988] = 1.0
    p = PreprocessParams()
    median = median_filter(noisy, p.median_ksize)
    denoised = gaussian_filter(median, p.gaussian_ksize, p.gaussian_sigma)
    stretched = contrast_stretch(denoised, p.stretch_low_pct, p.stretch_high_pct)
    enhanced = clahe(stretched, p.clahe_clip_limit, p.clahe_tile_grid)
    # The template is already skull-stripped, so this stage shows NeuroSeg's brain
    # mask outline on the enhanced image rather than a dramatic skull removal.
    brain = bm.extract_brain_mask(noisy)
    stripped = enhanced * brain
    prepared = stripped.copy()
    if brain.any():
        lo, hi = np.percentile(prepared[brain], [1, 99])
        prepared = np.where(brain, np.clip((prepared - lo) / max(hi - lo, 1e-6), 0, 1), 0).astype(np.float32)
    for name, img in [("proc_0_input", noisy), ("proc_1_denoised", denoised), ("proc_2_enhanced", enhanced),
                      ("proc_3_stripped", overlay(stripped, brain, (168, 184, 160), fill=0.0, width=2)), ("proc_4_prepared", prepared)]:
        to_png(img, name)
    # Single-step stages for the landing page's step-by-step comparison slider.
    for name, img in [("step_median", median), ("step_gaussian", denoised), ("step_stretch", stretched), ("step_clahe", enhanced)]:
        to_png(img, name)
    info["processing_slice"] = z

    # 3. Segmentation demo. On the textured template the threshold algorithms do not
    # isolate a drawn region with default settings, so the demo uses NeuroSeg's
    # synthetic test phantom (the same design as the unit-test phantom), whose
    # true lesion mask is known exactly.
    seg_img, lesion = make_phantom()
    demo = WorkingImage(pixels=seg_img, source=src, selection=SliceSelection(), pixel_spacing_mm=None)
    to_png(seg_img, "seg_input")
    cfg0 = PipelineConfig()
    shared = preprocess_and_mask(demo, cfg0)
    results = {}
    for key, spec in ((k, ALGORITHMS[k]) for k in CLASSICAL):
        res = run_analysis(demo, PipelineConfig(algorithm=key), truth=lesion, pre_and_roi=shared)
        to_png(overlay(seg_img, res.segmentation.refined_mask, config.ALGORITHM_COLORS[key]), f"seg_{key}")
        ev = res.evaluation
        if key == "otsu":
            # Segmentation walkthrough: preprocessed input, candidate region highlighted in
            # terracotta, and a pixel comparison with the known true mask
            # (sage = found, terracotta = extra, dark olive = missed).
            to_png(shared[0], "seg_pre")
            to_png(overlay(seg_img, res.segmentation.refined_mask, (197, 143, 120), fill=0.6, width=2), "seg_highlight")
            m = res.segmentation.refined_mask
            cmp_img = cv2.cvtColor((np.clip(seg_img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.55
            for sel, col in [(m & lesion, (168, 184, 160)), (m & ~lesion, (197, 143, 120)), (~m & lesion, (90, 100, 70))]:
                cmp_img[sel] = col
            to_png(cmp_img.astype(np.uint8), "seg_compare")
        results[key] = {
            "label": spec.label,
            "regions": len(res.regions),
            "area_px": int(res.segmentation.refined_mask.sum()),
            "dice": None if ev.dice is None else round(ev.dice, 3),
            "iou": None if ev.iou is None else round(ev.iou, 3),
            "sensitivity": None if ev.sensitivity is None else round(ev.sensitivity, 3),
            "specificity": None if ev.specificity is None else round(ev.specificity, 3),
        }
    info["segmentation_demo"] = results
    info["true_area_px"] = int(lesion.sum())
    (OUT / "landing_assets.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

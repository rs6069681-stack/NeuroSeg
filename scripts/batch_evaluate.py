"""
Batch evaluation: run every selected algorithm on every image of a dataset
that has ground-truth masks, and write the results to CSV.

This is how the research results tables are produced: identical settings for
every image, every number traceable to an image file, and the exact
configuration saved next to the results so the run can be repeated.

Examples (run from the NeuroSeg folder):

    # LGG dataset: image "X.tif" with mask "X_mask.tif" in the same folder
    python scripts/batch_evaluate.py --images path/to/lgg --recursive ^
        --pattern "*.tif" --mask-suffix _mask --channel 1 --out results/lgg.csv

    # NIfTI volumes: evaluate every axial slice whose mask is not empty
    python scripts/batch_evaluate.py --images imgs --masks segs --pattern "*_flair.nii.gz" ^
        --mask-name-replace _flair _seg --axis 2 --no-brain-mask --out results/brats.csv

(On Windows the ^ character continues a command on the next line.)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import NeuroSegError  # noqa: E402
from core.image_loader import _select_2d, extract_slice, load_source  # noqa: E402
from core.models import SliceSelection  # noqa: E402
from core.pipeline import ALGORITHMS, PipelineConfig, preprocess_and_mask, run_analysis  # noqa: E402
from utils.validation import validate_mask_shape  # noqa: E402

METRICS = ["dice", "iou", "sensitivity", "specificity"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="Folder with the MRI images")
    ap.add_argument("--masks", type=Path, default=None, help="Folder with masks (default: same as --images)")
    ap.add_argument("--out", required=True, type=Path, help="Per-image results CSV to write")
    ap.add_argument("--pattern", default="*.tif", help="Glob for image files (default: *.tif)")
    ap.add_argument("--recursive", action="store_true", help="Search sub-folders too")
    ap.add_argument("--mask-suffix", default="_mask", help="Mask = image name + suffix (default: _mask)")
    ap.add_argument("--mask-name-replace", nargs=2, metavar=("OLD", "NEW"), default=None,
                    help="Mask name = image name with OLD replaced by NEW (overrides --mask-suffix)")
    ap.add_argument("--channel", type=int, default=None, help="Channel to use for colour/multichannel images")
    ap.add_argument("--axis", type=int, default=None, choices=[0, 1, 2], help="Slice axis for 3D volumes")
    ap.add_argument("--volume-index", type=int, default=None, help="Volume index for 4D files")
    ap.add_argument("--algorithms", default=",".join(ALGORITHMS), help="Comma-separated list")
    ap.add_argument("--config", type=Path, default=None, help="JSON file with pipeline parameters")
    ap.add_argument("--no-brain-mask", action="store_true", help="Skip brain extraction (skull-stripped data)")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N images (for a quick test)")
    return ap.parse_args(argv)


def _split_name(path: Path) -> tuple[str, str]:
    """('X', '.nii.gz') for 'X.nii.gz', ('X', '.tif') for 'X.tif'."""
    name = path.name
    if name.lower().endswith(".nii.gz"):
        return name[:-7], name[-7:]
    return path.stem, path.suffix


def find_pairs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    """Pair each image with its mask; images without a mask are reported and skipped."""
    globber = args.images.rglob if args.recursive else args.images.glob
    mask_root = args.masks or args.images
    pairs, missing = [], []
    for img_path in sorted(globber(args.pattern)):
        stem, ext = _split_name(img_path)
        if args.mask_name_replace is None and stem.endswith(args.mask_suffix):
            continue  # this file is itself a mask
        if args.mask_name_replace:
            old, new = args.mask_name_replace
            if old not in img_path.name:
                continue
            mask_name = img_path.name.replace(old, new)
        else:
            mask_name = f"{stem}{args.mask_suffix}{ext}"
        rel_dir = img_path.parent.relative_to(args.images)
        mask_path = mask_root / rel_dir / mask_name
        if mask_path.exists():
            pairs.append((img_path, mask_path))
        else:
            missing.append(img_path)
    if missing:
        print(f"Skipped {len(missing)} image(s) with no matching mask, e.g. {missing[0].name}")
    return pairs[: args.limit] if args.limit else pairs


def build_config(args: argparse.Namespace) -> PipelineConfig:
    if args.config:
        cfg = PipelineConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    else:
        cfg = PipelineConfig()
    if args.no_brain_mask:
        cfg = replace(cfg, brain_mask_enabled=False)
    return cfg


def evaluate_pair(img_path: Path, mask_path: Path, args, base_cfg: PipelineConfig, algorithms: list[str]) -> list[dict]:
    """All result rows for one image file (one per slice and algorithm)."""
    src = load_source(img_path.name, img_path.read_bytes())
    mask_src = load_source(mask_path.name, mask_path.read_bytes())

    # Decide which 2D images to evaluate.
    if src.is_volume:
        if args.axis is None:
            raise NeuroSegError(f"{img_path.name} is a 3D volume; pass --axis 0, 1 or 2.")
        mask_vol = mask_src.data
        n = src.data.shape[args.axis]
        # Standard 2D protocol for volumes: only slices that contain annotation.
        indices = [i for i in range(n) if np.take(mask_vol, i, axis=args.axis).any()]
        selections = [SliceSelection(axis=args.axis, index=i, volume_index=args.volume_index) for i in indices]
    else:
        selections = [SliceSelection(channel=args.channel)]

    rows = []
    for sel in selections:
        image = extract_slice(src, sel)
        if mask_src.is_volume:
            truth_raw, _ = _select_2d(mask_src, SliceSelection(axis=sel.axis, index=sel.index))
        else:
            truth_raw = mask_src.data if mask_src.data.ndim == 2 else mask_src.data.max(axis=2)
        truth = np.asarray(truth_raw) > 0
        validate_mask_shape(truth, image.shape)

        shared = preprocess_and_mask(image, base_cfg)  # identical input for all algorithms
        for name in algorithms:
            cfg = replace(base_cfg, algorithm=name, algorithm_params=None)
            res = run_analysis(image, cfg, truth=truth, pre_and_roi=shared)
            ev = res.evaluation
            rows.append({
                "image": str(img_path.relative_to(args.images)),
                "slice": sel.describe(),
                "algorithm": name,
                "truth_empty": not truth.any(),
                "truth_area_px": int(truth.sum()),
                "pred_area_px": int(res.segmentation.refined_mask.sum()),
                "regions": len(res.regions),
                "time_ms": res.segmentation.timing_ms["total_ms"],
                "tp": ev.tp, "fp": ev.fp, "fn": ev.fn, "tn": ev.tn,
                "dice": ev.dice, "iou": ev.iou,
                "sensitivity": ev.sensitivity, "specificity": ev.specificity,
            })
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD and median per algorithm. Undefined metrics are excluded, and counted."""
    out = []
    for name, g in df.groupby("algorithm", sort=False):
        row = {
            "algorithm": name,
            "images": len(g),
            "images_with_empty_truth": int(g["truth_empty"].sum()),
            "time_ms_median": round(float(g["time_ms"].median()), 3),
        }
        for m in METRICS:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            row[f"{m}_n"] = len(vals)
            row[f"{m}_mean"] = round(float(vals.mean()), 4) if len(vals) else None
            row[f"{m}_sd"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else None
            row[f"{m}_median"] = round(float(vals.median()), 4) if len(vals) else None
        out.append(row)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.images.is_dir():
        print(f"Image folder not found: {args.images}")
        return 2
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    unknown = [a for a in algorithms if a not in ALGORITHMS]
    if unknown:
        print(f"Unknown algorithm(s): {', '.join(unknown)}. Choose from: {', '.join(ALGORITHMS)}")
        return 2

    cfg = build_config(args)
    pairs = find_pairs(args)
    if not pairs:
        print("No image/mask pairs found. Check --pattern, --mask-suffix and the folders.")
        return 1
    print(f"Evaluating {len(pairs)} image(s) with: {', '.join(algorithms)}")

    rows, failures = [], []
    for i, (img_path, mask_path) in enumerate(pairs, start=1):
        try:
            rows.extend(evaluate_pair(img_path, mask_path, args, cfg, algorithms))
        except NeuroSegError as exc:
            failures.append({"image": str(img_path), "error": str(exc)})
        if i % 25 == 0 or i == len(pairs):
            print(f"  {i}/{len(pairs)} done")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    summary_path = args.out.with_name(args.out.stem + "_summary.csv")
    if not df.empty:
        summarise(df).to_csv(summary_path, index=False)

    run_info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "algorithms": algorithms,
        "pipeline_config": cfg.to_dict(),
        "images_evaluated": len(pairs) - len(failures),
        "failures": failures,
    }
    config_path = args.out.with_name(args.out.stem + "_config.json")
    config_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print(f"Results:  {args.out}")
    if not df.empty:
        print(f"Summary:  {summary_path}")
    print(f"Settings: {config_path}")
    if failures:
        print(f"{len(failures)} image(s) failed; see 'failures' in the settings file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

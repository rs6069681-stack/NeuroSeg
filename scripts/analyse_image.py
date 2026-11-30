"""
Run the full pipeline on one image from the command line.

Useful for checking the backend before the Streamlit interface exists.
Prints the region table (and metrics, if a mask is given) and saves the
preprocessed image, brain mask, segmentation mask and an annotated overlay.

Examples (from the NeuroSeg folder):

    python scripts/analyse_image.py path/to/image.tif --channel 1 --algorithm otsu
    python scripts/analyse_image.py brain.nii.gz --axis 2 --slice 80 --no-brain-mask
    python scripts/analyse_image.py image.tif --mask image_mask.tif --compare
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.comparison_engine import compare_algorithms  # noqa: E402
from core.errors import NeuroSegError  # noqa: E402
from core.image_loader import extract_slice, load_ground_truth, load_source, volume_shape  # noqa: E402
from core.metrics import format_metric  # noqa: E402
from core.models import SliceSelection  # noqa: E402
from core.pipeline import ALGORITHMS, PipelineConfig, run_analysis  # noqa: E402
from core.region_analysis import regions_to_table  # noqa: E402
from utils.image_utils import draw_regions, encode_png  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--mask", type=Path, default=None, help="Ground-truth mask (optional)")
    ap.add_argument("--algorithm", default="otsu", choices=list(ALGORITHMS))
    ap.add_argument("--compare", action="store_true", help="Run all algorithms instead of one")
    ap.add_argument("--channel", type=int, default=None)
    ap.add_argument("--axis", type=int, default=None, choices=[0, 1, 2])
    ap.add_argument("--slice", type=int, default=None)
    ap.add_argument("--volume-index", type=int, default=None)
    ap.add_argument("--no-brain-mask", action="store_true")
    ap.add_argument("--out", type=Path, default=config.PROCESSED_DIR / "cli")
    args = ap.parse_args(argv)

    try:
        src = load_source(args.image.name, args.image.read_bytes())
        info = volume_shape(src)
        print(f"File: {src.file_name}  format: {src.file_format}  shape: {info['shape']}  "
              f"channels: {src.channels}  volume: {src.is_volume}")
        sel = SliceSelection(axis=args.axis, index=args.slice, volume_index=args.volume_index, channel=args.channel)
        image = extract_slice(src, sel)
        truth = None
        if args.mask:
            truth = load_ground_truth(args.mask.name, args.mask.read_bytes(), sel, image.shape)

        cfg = replace(PipelineConfig(), brain_mask_enabled=not args.no_brain_mask)
        args.out.mkdir(parents=True, exist_ok=True)

        if args.compare:
            cmp = compare_algorithms(image, cfg, truth=truth)
            print(cmp.summary.drop(columns=["key"]).to_string(index=False))
            for name, res in cmp.results.items():
                overlay = draw_regions(res.preprocessed, res.regions, config.ALGORITHM_COLORS[name])
                (args.out / f"overlay_{name}.png").write_bytes(encode_png(overlay))
        else:
            res = run_analysis(image, replace(cfg, algorithm=args.algorithm), truth=truth)
            seg = res.segmentation
            print(f"Algorithm: {ALGORITHMS[args.algorithm].label}  threshold: {seg.threshold_used}  "
                  f"time: {seg.timing_ms['total_ms']:.2f} ms  candidate regions: {len(res.regions)}")
            table = regions_to_table(res.regions)
            print(table.to_string(index=False) if not table.empty else "No candidate regions found.")
            if res.evaluation:
                ev = res.evaluation
                print(f"Dice {format_metric(ev.dice)}  IoU {format_metric(ev.iou)}  "
                      f"Sensitivity {format_metric(ev.sensitivity)}  "
                      f"Specificity {format_metric(ev.specificity)} ({ev.specificity_region})")
            else:
                print(config.NO_GROUND_TRUTH_TEXT)
            (args.out / "preprocessed.png").write_bytes(encode_png(res.preprocessed))
            (args.out / "brain_mask.png").write_bytes(encode_png(res.brain_mask))
            (args.out / "mask.png").write_bytes(encode_png(seg.refined_mask))
            overlay = draw_regions(res.preprocessed, res.regions, config.ALGORITHM_COLORS[args.algorithm])
            (args.out / "overlay.png").write_bytes(encode_png(overlay))
        print(f"Images saved to {args.out}")
        print(config.DISCLAIMER_TEXT)
        return 0
    except NeuroSegError as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

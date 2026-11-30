"""
PDF analysis report, built with ReportLab.

Sections, in order:
    1. Title, date and disclaimer
    2. Image details
    3. Images: original, preprocessed, brain region, segmentation overlay
    4. Algorithm and every parameter used
    5. Candidate region measurements
    6. Algorithm comparison (if one was run on the same image)
    7. Evaluation against ground truth, or a statement that none was given
    8. Limitations

Every number in the report is copied from the analysis objects; the report
never computes or estimates anything new.
"""

from __future__ import annotations

import io
import platform
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config
from core.metrics import format_metric
from core.models import AnalysisResult
from reporting.figures import comparison_bar_chart, metrics_chart, side_by_side_figure
from utils.image_utils import draw_regions, make_overlay

NAVY = colors.HexColor("#0B1F3A")
BLUE = colors.HexColor("#2F80D1")
LIGHT = colors.HexColor("#F2F6FB")
BORDER = colors.HexColor("#D7E1EE")
MUTED = colors.HexColor("#4A5D78")

LIMITATIONS = [
    "NeuroSeg is an academic research prototype. It is not a medical device and must not be used for "
    "diagnosis, treatment or any clinical decision.",
    "Candidate regions are areas whose intensity and shape differ from their surroundings under the chosen "
    "settings. They are not confirmed tumours, and normal anatomy (for example vessels, ventricles or "
    "remaining skull) can also appear as candidates.",
    "Results depend strongly on the MRI sequence, image quality and the parameters chosen, and one set "
    "of parameters will not suit every image.",
    "Each analysis processes a single 2D slice. Three-dimensional context is not used.",
    "Areas and lengths are in pixels unless the file stored a physical pixel size (NIfTI).",
    "Processing times depend on the computer and image size and are not comparable across machines.",
    "Accuracy metrics apply only to the image evaluated here. Results that generalise require evaluation "
    "over a full annotated dataset (see scripts/batch_evaluate.py).",
]


def _limitations(algorithm: str) -> list[str]:
    """The fixed limitations, plus the U-Net's own caveats when it produced the result."""
    if algorithm != "unet":
        return LIMITATIONS
    return LIMITATIONS + [
        "This result was produced by a U-Net neural network, the only machine-learning method in NeuroSeg. "
        + config.UNET_REPORTED_RESULT,
        "A neural network can miss or invent regions without an obvious reason; its output must be checked "
        "against the image by an expert.",
    ]


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=18, textColor=NAVY, alignment=TA_LEFT,
                                spaceAfter=2),
        "subtitle": ParagraphStyle("st", parent=base["Normal"], fontSize=9.5, textColor=MUTED, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=10,
                             spaceAfter=5),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9, leading=12.5, textColor=NAVY),
        "small": ParagraphStyle("s", parent=base["Normal"], fontSize=7.8, leading=10, textColor=MUTED),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontSize=7.8, leading=9.5, textColor=NAVY),
        "warn": ParagraphStyle("w", parent=base["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#6B4E00"),
                               backColor=colors.HexColor("#FFF8E6"), borderColor=colors.HexColor("#F2D59A"),
                               borderWidth=0.6, borderPadding=6, spaceBefore=4, spaceAfter=10),
    }


def _table(rows: list[list], col_widths: list[float] | None = None, header: bool = True) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.8),
        ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.8)]
        style += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    else:
        style += [("BACKGROUND", (0, 0), (0, -1), LIGHT), ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 7.8)]
    t.setStyle(TableStyle(style))
    return t


def _png(data: bytes, width: float) -> Image:
    img = Image(io.BytesIO(data))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width, width * ratio
    return img


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "NeuroSeg - " + config.DISCLAIMER_TEXT)
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(result: AnalysisResult, out_path: Path, comparison=None) -> Path:
    """Write the PDF to out_path and return it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = _styles()
    width = A4[0] - 36 * mm
    image = result.image
    src = image.source
    seg = result.segmentation
    algo_label = config.ALGORITHM_LABELS.get(seg.algorithm, seg.algorithm)
    color = config.ALGORITHM_COLORS.get(seg.algorithm, (79, 195, 247))
    story: list = []

    # 1. Title -----------------------------------------------------------
    story.append(Paragraph("NeuroSeg analysis report", s["title"]))
    ref = f"Analysis #{result.saved_id} · " if result.saved_id else ""
    story.append(Paragraph(f"{ref}Generated {datetime.now():%d %B %Y, %H:%M} · "
                           "Brain MRI candidate-region segmentation · "
                           + ("AI (U-Net) model" if seg.algorithm == "unet" else "classical image processing"), s["subtitle"]))
    story.append(Paragraph(f"<b>Disclaimer.</b> {config.DISCLAIMER_TEXT} Regions in this report are "
                           "<i>candidate regions</i> for review; none is a confirmed tumour.", s["warn"]))

    # 2. Image details ---------------------------------------------------
    h, w = image.shape
    spacing = (f"{image.pixel_spacing_mm[0]:.3g} x {image.pixel_spacing_mm[1]:.3g} mm"
               if image.pixel_spacing_mm else "not stored in the file (measurements in pixels)")
    story.append(Paragraph("1. Image", s["h2"]))
    story.append(_table([
        ["File", src.file_name],
        ["Format", src.file_format.upper() + (" (3D volume)" if src.is_volume else "")],
        ["Slice / channel", image.selection.describe()],
        ["Working size", f"{w} x {h} pixels"],
        ["Pixel spacing", spacing],
        ["SHA-256", src.file_hash],
    ], [35 * mm, width - 35 * mm], header=False))

    # 3. Images -----------------------------------------------------------
    story.append(Paragraph("2. Images", s["h2"]))
    overlay = draw_regions(make_overlay(result.preprocessed, seg.refined_mask, color, 0.3), result.regions, color)
    fig = side_by_side_figure({
        "Original": image.pixels,
        "Preprocessed": result.preprocessed,
        "Brain region" if result.brain_mask_enabled else "Non-zero area": result.brain_mask,
        f"Candidates ({len(result.regions)})": overlay,
    })
    story.append(_png(fig, width))
    story.append(Paragraph("Original and processed images are shown separately; the original file is not modified.",
                           s["small"]))

    # 4. Method and parameters --------------------------------------------
    story.append(Paragraph("3. Method and parameters", s["h2"]))
    cfg = result.config
    rows = [["Stage", "Settings"]]
    rows.append(["Preprocessing", Paragraph(" &rarr; ".join(result.preprocessing_steps) or "none", s["cell"])])
    rows.append(["Brain extraction", Paragraph(
        ("on: " + ", ".join(f"{k} {_fmt(v)}" for k, v in cfg.get("brain_mask", {}).items()))
        if result.brain_mask_enabled else "off (non-zero image area used as brain region)", s["cell"])])
    rows.append(["Algorithm", Paragraph(f"<b>{algo_label}</b>: " + (", ".join(
        f"{k} {_fmt(v)}" for k, v in seg.params.items()) or "no parameters"), s["cell"])])
    rows.append(["Threshold used", f"{seg.threshold_used:.1f} (0-255 scale)" if seg.threshold_used is not None
                 else "local, per pixel"])
    rows.append(["Refinement", Paragraph(", ".join(f"{k} {_fmt(v)}" for k, v in cfg.get("morphology", {}).items()),
                                         s["cell"])])
    rows.append(["Candidate filter", Paragraph(", ".join(f"{k} {_fmt(v)}" for k, v in cfg.get("region_filter", {}).items()),
                                               s["cell"])])
    rows.append(["Processing time", f"{seg.timing_ms['total_ms']:.2f} ms (segmentation + refinement, median of "
                                    f"{cfg.get('timing_repeats', 1)} runs) on {platform.processor() or platform.machine()}"])
    story.append(_table(rows, [35 * mm, width - 35 * mm]))

    # 5. Regions ------------------------------------------------------------
    story.append(Paragraph("4. Candidate region measurements", s["h2"]))
    if result.regions:
        has_mm = result.regions[0].area_mm2 is not None
        head = ["#", "Area (px)"] + (["Area (mm²)"] if has_mm else []) + \
               ["Perim. (px)", "Centroid (x, y)", "BBox (x, y, w, h)", "Circ.", "Solid.", "Ecc.", "Contrast"]
        rows = [head]
        shown = result.regions[:25]
        for r in shown:
            rows.append([r.label, f"{r.area_px:,}"] + ([f"{r.area_mm2:g}"] if has_mm else []) + [
                f"{r.perimeter_px:.1f}", f"{r.centroid_xy[0]:.1f}, {r.centroid_xy[1]:.1f}",
                ", ".join(str(v) for v in r.bbox_xywh), f"{r.circularity:.3f}", f"{r.solidity:.3f}",
                f"{r.eccentricity:.3f}", f"{r.contrast:+.3f}"])
        story.append(_table(rows))
        note = f"{len(result.regions)} candidate region(s), ranked by {cfg.get('region_filter', {}).get('rank_by', 'area')}."
        if len(result.regions) > len(shown):
            note += f" The first {len(shown)} are listed."
        story.append(Paragraph(note + " Circ. = circularity 4&pi;A/P²; Solid. = solidity; Ecc. = eccentricity; "
                               "Contrast = mean inside minus mean of a 5-pixel surrounding ring (0-1 scale).",
                               s["small"]))
    else:
        story.append(Paragraph("No candidate region passed the filters with these settings.", s["body"]))

    # 6. Comparison ---------------------------------------------------------
    if comparison is not None:
        story.append(Paragraph("5. Algorithm comparison on the same image", s["h2"]))
        summ = comparison.summary
        cols = ["Algorithm", "Time (ms)", "Regions", "Total area (px)", "Threshold (0-255)"]
        def cell(col: str, v) -> str:
            if v is None or v != v:  # None or NaN
                return "-"
            if col == "Time (ms)":
                return f"{v:.2f}"
            if col == "Threshold (0-255)":
                return f"{v:.1f}"
            return f"{v:,}" if isinstance(v, int) else str(v)

        rows = [cols] + [[cell(c, v) for c, v in zip(cols, row)] for row in summ[cols].itertuples(index=False)]
        block = [_table(rows), Spacer(1, 4)]
        charts = Table([[
            _png(comparison_bar_chart(summ, "Time (ms)", "Processing time", "ms"), width / 2 - 4),
            _png(comparison_bar_chart(summ, "Total area (px)", "Total candidate area", "px"), width / 2 - 4),
        ]], colWidths=[width / 2, width / 2])
        story.append(KeepTogether(block + [charts]))

    # 7. Evaluation ---------------------------------------------------------
    n = 6 if comparison is not None else 5
    story.append(Paragraph(f"{n}. Evaluation against ground truth", s["h2"]))
    ev = result.evaluation
    if ev is None:
        story.append(Paragraph(f"<b>{config.NO_GROUND_TRUTH_TEXT}</b> Dice, IoU, sensitivity and specificity "
                               "require an expert-annotated mask of this image and are not estimated.", s["body"]))
    else:
        story.append(Paragraph(f"Ground-truth mask: {result.truth_name or 'supplied by the user'}. "
                               f"Specificity is computed {'inside the brain region' if ev.specificity_region == 'brain_mask' else 'over the whole image'}.",
                               s["body"]))
        story.append(Spacer(1, 4))
        story.append(_table([
            ["Metric", "Value", "Formula"],
            ["Dice", format_metric(ev.dice), "2TP / (2TP + FP + FN)"],
            ["IoU", format_metric(ev.iou), "TP / (TP + FP + FN)"],
            ["Sensitivity", format_metric(ev.sensitivity), "TP / (TP + FN)"],
            ["Specificity", format_metric(ev.specificity), "TN / (TN + FP)"],
            ["Pixel counts", f"TP {ev.tp:,}  FP {ev.fp:,}  FN {ev.fn:,}  TN {ev.tn:,}", ""],
        ], [35 * mm, 60 * mm, width - 95 * mm]))
        if comparison is not None and "Dice" in comparison.summary.columns:
            story.append(Spacer(1, 6))
            story.append(_png(metrics_chart(comparison.summary), width * 0.85))
        story.append(Paragraph("'undefined' means the formula divides by zero, for example when the ground truth is empty.",
                               s["small"]))

    # 8. Limitations ---------------------------------------------------------
    story.append(KeepTogether([Paragraph(f"{n + 1}. Limitations", s["h2"])] +
                              [Paragraph(f"&bull; {t}", s["body"]) for t in _limitations(seg.algorithm)]))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm, title="NeuroSeg analysis report",
                            author="NeuroSeg", subject=f"{src.file_name} - {algo_label}")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out_path

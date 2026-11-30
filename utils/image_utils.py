"""
Small image helpers shared by the core, the UI and the report builder.

Core algorithms work on float32 images in [0, 1]. OpenCV functions often
need uint8 images in [0, 255]; the two converters below are the only place
where that conversion happens, so rounding behaves the same everywhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import cv2
import numpy as np

if TYPE_CHECKING:  # avoid a circular import at runtime
    from core.models import RegionStats


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a float image in [0, 1] to uint8 in [0, 255] (values clipped)."""
    if img.dtype == np.uint8:
        return img.copy()
    return np.clip(np.rint(img.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)


def to_float(img: np.ndarray) -> np.ndarray:
    """Convert a uint8 image to float32 in [0, 1]. Float input is clipped."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    """Return an RGB uint8 copy of a grayscale image for drawing on."""
    u8 = to_uint8(img)
    return np.dstack([u8, u8, u8])


def make_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (79, 195, 247),
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a coloured mask over a grayscale image. Returns RGB uint8."""
    rgb = gray_to_rgb(image).astype(np.float32)
    m = mask.astype(bool)
    colour = np.array(color, dtype=np.float32)
    rgb[m] = (1.0 - alpha) * rgb[m] + alpha * colour
    return np.clip(rgb, 0, 255).astype(np.uint8)


def draw_regions(
    image: np.ndarray,
    regions: Iterable["RegionStats"],
    color: tuple[int, int, int] = (79, 195, 247),
    draw_boxes: bool = True,
    draw_labels: bool = True,
) -> np.ndarray:
    """Draw contours, bounding boxes, centroids and region numbers. RGB uint8."""
    canvas = image.copy() if image.ndim == 3 else gray_to_rgb(image)
    canvas = np.ascontiguousarray(canvas)
    box_color = tuple(int(c * 0.7) for c in color)
    for region in regions:
        contour = region.contour.reshape(-1, 1, 2).astype(np.int32)
        cv2.drawContours(canvas, [contour], -1, color, 1, lineType=cv2.LINE_AA)
        if draw_boxes:
            x, y, w, h = region.bbox_xywh
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), box_color, 1)
        cx, cy = region.centroid_xy
        cv2.drawMarker(
            canvas, (int(round(cx)), int(round(cy))), (255, 255, 255),
            markerType=cv2.MARKER_CROSS, markerSize=6, thickness=1,
        )
        if draw_labels:
            x, y, _, _ = region.bbox_xywh
            cv2.putText(
                canvas, str(region.label), (x, max(y - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
            )
    return canvas


def overlap_map(pred: np.ndarray, truth: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
    """Colour-code agreement: TP green, FP red, FN blue. Returns RGB uint8."""
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    if image is None:
        canvas = np.zeros(pred.shape + (3,), dtype=np.uint8)
    else:
        canvas = (gray_to_rgb(image).astype(np.float32) * 0.6).astype(np.uint8)
    canvas[pred & truth] = (76, 175, 80)
    canvas[pred & ~truth] = (229, 57, 53)
    canvas[~pred & truth] = (30, 136, 229)
    return canvas


def encode_png(img: np.ndarray) -> bytes:
    """Encode a grayscale (float or uint8) or RGB uint8 image as PNG bytes."""
    if img.dtype == bool:
        arr = img.astype(np.uint8) * 255
    elif img.ndim == 2:
        arr = to_uint8(img)
    else:
        arr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)  # OpenCV writes BGR
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def disk(radius: int) -> np.ndarray:
    """Elliptical structuring element of the given radius (uint8)."""
    radius = max(int(radius), 0)
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

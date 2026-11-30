"""
Static figures for the PDF report, drawn with Matplotlib.

The "Agg" backend renders straight to PNG bytes without opening a window,
which is what a report generator running inside Streamlit needs.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

NAVY = "#0B1F3A"
GRID = "#E3EAF3"


def _to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def side_by_side_figure(images: dict[str, np.ndarray]) -> bytes:
    """Images in one row with titles. Grayscale floats or RGB uint8."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.2))
    axes = np.atleast_1d(axes)
    for ax, (title, img) in zip(axes, images.items()):
        if img.ndim == 2:
            ax.imshow(img.astype(float), cmap="gray", vmin=0, vmax=1 if img.dtype != np.uint8 else 255)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9, color=NAVY)
        ax.axis("off")
    fig.tight_layout()
    return _to_png(fig)


def _hex(algorithm_key: str) -> str:
    r, g, b = config.ALGORITHM_COLORS.get(algorithm_key, (47, 128, 209))
    return f"#{r:02x}{g:02x}{b:02x}"


def comparison_bar_chart(summary: pd.DataFrame, column: str, title: str, unit: str = "") -> bytes:
    """One bar per algorithm for one summary column."""
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    labels = [l.replace(" threshold", "\nthreshold").replace("Marker-controlled ", "Marker-ctrl.\n")
              for l in summary["Algorithm"]]
    values = pd.to_numeric(summary[column], errors="coerce").fillna(0).to_numpy()
    bars = ax.bar(labels, values, color=[_hex(k) for k in summary["key"]], width=0.6)
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:,.0f}" if v >= 100 else f"{v:.3g}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom",
                    fontsize=7, color=NAVY, xytext=(0, 2), textcoords="offset points")
    ax.set_title(title, fontsize=9, color=NAVY, loc="left")
    ax.set_ylabel(unit, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(values.max() * 1.18, 1e-9))
    fig.tight_layout()
    return _to_png(fig)


def metrics_chart(summary: pd.DataFrame) -> bytes:
    """Grouped bars of Dice, IoU, sensitivity and specificity per algorithm."""
    metrics = ["Dice", "IoU", "Sensitivity", "Specificity"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    n = len(summary)
    width = 0.8 / max(n, 1)
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(summary.iterrows()):
        vals = [row.get(m) for m in metrics]
        heights = [float(v) if v is not None and not pd.isna(v) else np.nan for v in vals]  # undefined -> no bar
        ax.bar(x + (i - (n - 1) / 2) * width, heights, width, label=row["Algorithm"], color=_hex(row["key"]))
    ax.set_xticks(x, metrics, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0-1)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Evaluation metrics by algorithm (undefined values have no bar)", fontsize=9, color=NAVY, loc="left")
    fig.tight_layout()
    return _to_png(fig)

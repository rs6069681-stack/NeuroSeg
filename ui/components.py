"""Reusable interface components shared by the pages."""

from __future__ import annotations

import html
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from core.errors import NeuroSegError
from ui import state
from ui.theme import chart_colors
from utils.image_utils import to_uint8

NAVY = "#35443C"
BLUE = "#78856B"
GRID = "#E8DECF"
DARK = "#2E3631"


# ---------------------------------------------------------------------------
# Cards and notices
# ---------------------------------------------------------------------------
def metric_cards(items: Iterable[tuple[str, str] | tuple[str, str, str]]) -> None:
    """A responsive row of cards. Each item: (label, value) or (label, value, note)."""
    cards = []
    for item in items:
        label, value = item[0], item[1]
        note = item[2] if len(item) > 2 else ""
        cards.append(
            f'<div class="ns-card"><div class="ns-card-label">{html.escape(str(label))}</div>'
            f'<div class="ns-card-value">{html.escape(str(value))}</div>'
            + (f'<div class="ns-card-note">{html.escape(str(note))}</div>' if note else "")
            + "</div>"
        )
    st.markdown(f'<div class="ns-cards">{"".join(cards)}</div>', unsafe_allow_html=True)


def panel(title: str, body: str, swatch: tuple[int, int, int] | None = None) -> None:
    sw = ""
    if swatch:
        sw = f'<span class="ns-swatch" style="background: rgb{tuple(swatch)}"></span>'
    st.markdown(
        f'<div class="ns-panel"><h4>{sw}{html.escape(title)}</h4><p>{html.escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def disclaimer() -> None:
    st.markdown(f'<div class="ns-disclaimer">{html.escape(config.DISCLAIMER_TEXT)}</div>',
                unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f'<div class="ns-caption">{html.escape(text)}</div>', unsafe_allow_html=True)


def require(key: str, message: str, page: str, label: str) -> bool:
    """
    Show a friendly notice with a link to the page that produces `key` when it
    is missing. Returns True if the data is present.
    """
    if state.get(key) is not None:
        return True
    st.info(message, icon=":material/info:")
    st.page_link(page, label=label, icon=":material/arrow_forward:")
    return False


def show_error(exc: Exception) -> None:
    """Expected errors get their user message; anything else is shown in full."""
    if isinstance(exc, NeuroSegError):
        st.error(str(exc), icon=":material/error:")
    else:
        st.exception(exc)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def show_image(img: np.ndarray, title: str, width: int | str = "stretch") -> None:
    """Display a float/uint8 grayscale or RGB uint8 image with a caption."""
    caption(title)
    arr = to_uint8(img) if img.ndim == 2 and img.dtype != bool else img
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    st.image(arr, width=width, clamp=True)


def image_row(images: list[tuple[np.ndarray, str]]) -> None:
    """Images side by side at equal width."""
    cols = st.columns(len(images))
    for col, (img, title) in zip(cols, images):
        with col:
            show_image(img, title)


# ---------------------------------------------------------------------------
# Charts (Plotly)
# ---------------------------------------------------------------------------
def _style(fig: go.Figure, height: int = 300, x_title: str = "", y_title: str = "") -> go.Figure:
    """Shared chart look, following the colour mode (dark or light)."""
    c = chart_colors()
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=c["plot"],
        font=dict(color=c["text"], size=13),
        title_font=dict(size=16, color=c["text"]),
        showlegend=False,
        hoverlabel=dict(bgcolor=c["hover"], font_size=13),
    )
    axis = dict(gridcolor=c["grid"], zeroline=False, linecolor=c["text"], linewidth=1.2, showline=True,
                ticks="outside", tickcolor=c["text"], tickfont=dict(color=c["text"], size=13))
    fig.update_xaxes(title=dict(text=x_title, font=dict(size=14, color=c["text"])), **axis)
    fig.update_yaxes(title=dict(text=y_title, font=dict(size=14, color=c["text"])), **axis)
    return fig


def histogram_chart(images: dict[str, np.ndarray], mask: np.ndarray | None = None, title: str = "") -> None:
    """Intensity histograms (0-255) of one or more images, optionally inside a mask."""
    colors = ["#B3B28F", BLUE, "#C58F78"]
    fig = go.Figure()
    for i, (name, img) in enumerate(images.items()):
        values = to_uint8(img)
        if mask is not None:
            values = values[mask]
        counts = np.bincount(values.ravel(), minlength=256)
        fig.add_trace(go.Scatter(x=np.arange(256), y=counts, mode="lines", name=name,
                                 line=dict(color=colors[i % len(colors)], width=1.6)))
    _style(fig, 280, "Intensity (0-255)", "Pixel count")
    fig.update_layout(title=title, showlegend=True,
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    st.plotly_chart(fig, width="stretch")


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str, colors: list[str] | None = None,
              y_title: str = "") -> None:
    # Break long category names onto two lines so they stay horizontal.
    labels = [v.replace(" ", "<br>", 1) if isinstance(v, str) else v for v in df[x]]
    fig = go.Figure(go.Bar(x=labels, y=df[y], marker_color=colors or BLUE,
                           marker_line=dict(color=chart_colors()["text"], width=1.0),
                           text=df[y], texttemplate="%{text:.3~f}", textposition="outside",
                           textfont=dict(size=14, color=chart_colors()["text"]), cliponaxis=False))
    _style(fig, 320, "", y_title or y)
    fig.update_layout(title=title, bargap=0.45)
    fig.update_xaxes(tickfont=dict(size=13, color=chart_colors()["text"]), tickangle=0)
    values = pd.to_numeric(df[y], errors="coerce")
    if len(values) and (values.fillna(0) % 1 == 0).all():  # counts: whole-number ticks only
        fig.update_yaxes(dtick=max(1, int(values.max() // 5) or 1), rangemode="tozero")
    st.plotly_chart(fig, width="stretch")


def scatter_chart(df: pd.DataFrame, x: str, y: str, label: str, title: str) -> None:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="markers+text", text=df[label],
                               textposition="top center", marker=dict(color=BLUE, size=10)))
    _style(fig, 300, x, y)
    fig.update_layout(title=title)
    st.plotly_chart(fig, width="stretch")


def algorithm_hex(name: str) -> str:
    r, g, b = config.ALGORITHM_COLORS.get(name, (47, 128, 209))
    return f"#{r:02x}{g:02x}{b:02x}"

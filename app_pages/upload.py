"""MRI Upload page: load a file, choose a slice or channel, inspect the image."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from core.errors import NeuroSegError
from core.image_loader import AXIS_NAMES, extract_slice, load_source, volume_shape
from core.models import ImageSource, SliceSelection
from ui import state
from ui.components import caption, histogram_chart, metric_cards, show_error, show_image
from ui.theme import page_header

CHANNEL_NAMES = {0: "R", 1: "G", 2: "B"}


@st.cache_data(show_spinner="Reading file...", max_entries=4)
def _load(file_name: str, raw: bytes) -> ImageSource:
    return load_source(file_name, raw)


def _new_source(src: ImageSource) -> None:
    """Store a new source and reset the slice / channel selectors for it."""
    state.set(state.SOURCE, src)
    info = volume_shape(src)
    ss = st.session_state
    if src.is_volume:
        axis = 2 if 2 in info["slices_per_axis"] else next(iter(info["slices_per_axis"]))
        ss["w_sel_axis"] = axis
        ss["w_sel_index"] = info["slices_per_axis"][axis] // 2
        ss["w_sel_volume"] = 0
    ss["w_sel_channel"] = -1  # -1 = luminance


def _selection_widgets(src: ImageSource) -> SliceSelection:
    """Axis / slice / volume / channel selectors, depending on the file type."""
    info = volume_shape(src)
    ss = st.session_state
    if src.is_volume:
        st.markdown("**Slice selection** — this file is a 3D volume, so one 2D slice is processed at a time.")
        axes = list(info["slices_per_axis"])
        c1, c2, c3 = st.columns([1, 2, 1])
        with c1:
            axis = st.selectbox("Axis", axes, key="w_sel_axis",
                                format_func=lambda a: f"{AXIS_NAMES.get(a, a).capitalize()} ({a})"
                                if src.file_format == "nifti" else "Page")
        n = info["slices_per_axis"][axis]
        if ss.get("w_sel_index", 0) >= n:
            ss["w_sel_index"] = n // 2
        with c2:
            index = st.slider("Slice index", 0, n - 1, key="w_sel_index")
        volume = None
        if info["volumes"] > 1:
            with c3:
                volume = st.number_input("Volume (4D)", 0, info["volumes"] - 1, step=1, key="w_sel_volume")
        return SliceSelection(axis=int(axis), index=int(index),
                              volume_index=int(volume) if volume is not None else None)

    if src.channels > 1:
        st.markdown(
            "**Channel selection** — this image has several channels. Some datasets store a different "
            "MRI sequence in each channel (the LGG dataset stores FLAIR in channel 1), so pick one "
            "instead of averaging them."
        )
        options = [-1] + list(range(src.channels))
        channel = st.radio(
            "Channel", options, key="w_sel_channel", horizontal=True,
            format_func=lambda c: "Luminance (average)" if c == -1 else f"Channel {c} ({CHANNEL_NAMES.get(c, c)})",
        )
        thumbs = st.columns(max(src.channels, 4))
        for c, col in zip(range(src.channels), thumbs):
            with col:
                show_image(src.data[:, :, c], f"Channel {c} ({CHANNEL_NAMES.get(c, c)})")
        return SliceSelection(channel=None if channel == -1 else int(channel))
    return SliceSelection()


def main() -> None:
    page_header("MRI Upload", "Load a brain MRI image or volume, choose the slice to analyse and check its details.")
    st.markdown(
        """<div class="ns-upload-hero">
             <div class="ns-upload-icon">🧠</div>
             <div>
               <div class="ns-upload-step">Step 1 of 4 · Upload</div>
               <div class="ns-upload-title">Add a brain MRI scan</div>
               <div class="ns-upload-text">Drop one file below. It is read on this computer only and never sent anywhere.</div>
               <div class="ns-upload-chips"><span>🖼️ PNG / JPG</span><span>🧾 TIFF (multichannel, multi-page)</span>
                 <span>🧊 NIfTI .nii / .nii.gz</span><span>📦 up to """ + str(config.MAX_UPLOAD_MB) + """ MB</span></div>
             </div>
           </div>""",
        unsafe_allow_html=True,
    )

    exts = sorted({e.lstrip(".").split(".")[-1] for e in config.ALLOWED_EXTENSIONS} | {"nii.gz", "gz"})
    uploaded = st.file_uploader(
        "MRI image (PNG, JPG, TIFF) or volume (NIfTI .nii / .nii.gz)",
        type=exts, key="upload_file",
        help=f"Maximum {config.MAX_UPLOAD_MB} MB. Files stay on this computer.",
    )
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            src = _load(uploaded.name, raw_bytes)
            current = state.get(state.SOURCE)
            if current is None or current.file_hash != src.file_hash or current.file_name != src.file_name:
                _new_source(src)
                st.session_state[state.SOURCE_RAW] = raw_bytes  # kept so a saved analysis stores the original file
        except NeuroSegError as exc:
            show_error(exc)
            return

    src: ImageSource | None = state.get(state.SOURCE)
    if src is None:
        st.markdown(
            """<div class="ns-format-grid">
                 <div class="ns-format"><div class="ns-format-icon">🖼️</div><div class="ns-format-title">2D slice</div>
                   <div class="ns-format-text">PNG, JPG or single-page TIFF. Processed directly.</div></div>
                 <div class="ns-format"><div class="ns-format-icon">🎨</div><div class="ns-format-title">Multichannel TIFF</div>
                   <div class="ns-format-text">e.g. the LGG dataset. You choose which channel (sequence) to use.</div></div>
                 <div class="ns-format"><div class="ns-format-icon">🧊</div><div class="ns-format-title">3D / 4D volume</div>
                   <div class="ns-format-text">NIfTI or multi-page TIFF. You choose the axis and slice first.</div></div>
               </div>""",
            unsafe_allow_html=True,
        )
        st.caption("See data/samples/README.md for where to download public research datasets with ground-truth masks.")
        return
    if uploaded is None:
        st.caption(f"Currently loaded: **{src.file_name}**. Upload another file to replace it.")

    sel = _selection_widgets(src)
    image = state.get(state.IMAGE)
    if image is None or image.source.file_hash != src.file_hash or image.selection != sel:
        try:
            image = extract_slice(src, sel)
        except NeuroSegError as exc:
            show_error(exc)
            return
        state.set(state.IMAGE, image)

    h, w = image.shape
    raw = src.data
    metric_cards([
        ("Format", src.file_format.upper()),
        ("Working image", f"{w} × {h} px"),
        ("Source shape", " × ".join(str(s) for s in raw.shape)),
        ("Data type", str(raw.dtype)),
        ("Pixel spacing", f"{image.pixel_spacing_mm[0]:.2f}×{image.pixel_spacing_mm[1]:.2f} mm"
         if image.pixel_spacing_mm else "Unknown", "" if image.pixel_spacing_mm else "not stored in file; areas in pixels"),
    ])

    left, right = st.columns([1, 1])
    with left:
        st.markdown('<div class="ns-viewer-label">🩻 Working image · ' + image.selection.describe() + '</div>',
                    unsafe_allow_html=True)
        with st.container(key="ns_viewer"):
            show_image(image.pixels, "")
    with right:
        caption("Image details")
        p = image.pixels
        details = pd.DataFrame(
            [
                ("File name", src.file_name),
                ("SHA-256 (first 16)", src.file_hash[:16]),
                ("3D volume", "Yes" if src.is_volume else "No"),
                ("Channels in file", src.channels),
                ("Raw intensity range", f"{float(np.min(raw)):.4g} to {float(np.max(raw)):.4g}"),
                ("Normalisation", "÷255 (8-bit)" if raw.dtype == np.uint8 else "1st-99th percentile of non-zero pixels → 0..1"),
                ("Working mean / std", f"{p.mean():.3f} / {p.std():.3f}"),
                ("Zero (background) pixels", f"{(p == 0).mean():.1%}"),
            ],
            columns=["Property", "Value"],
        )
        details["Value"] = details["Value"].astype(str)
        st.dataframe(details, hide_index=True, width="stretch")
        histogram_chart({"Working image": p}, title="Intensity histogram")

    st.page_link("app_pages/preprocessing.py", label="Next: Preprocessing", icon=":material/arrow_forward:")


main()

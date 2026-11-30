"""
Page styling: colour modes, CSS and the page header.

Three colour modes, chosen in the sidebar:

* Dark  - near-black pages like the landing page (default);
* Light - warm ivory pages with a sand sidebar;
* Mixed - light pages with the landing page's dark sidebar and header.

Each mode has two parts: Streamlit's own theme (buttons, sliders, inputs,
tables), set through Streamlit's config at run time, and a CSS file for the
NeuroSeg cards, headers and sidebar. Streamlit sends its theme at the start
of a run, so after a change the app reruns once to apply it. NeuroSeg runs
locally for one user, so the mode is kept for the whole app process.
"""

from __future__ import annotations

import base64
import html

import streamlit as st
from streamlit import config as st_config

import config

MODES = ("Dark", "Light", "Mixed")
DEFAULT_MODE = "Dark"
_KEY = "ns_theme_mode"

_LIGHT_MAIN = {
    "base": "light", "primaryColor": "#35443C", "backgroundColor": "#FBF7F1",
    "secondaryBackgroundColor": "#EFE5D7", "textColor": "#2E3631", "borderColor": "#DCCDB8",
}
_LIGHT_SIDEBAR = {
    "backgroundColor": "#E5D8C6", "textColor": "#2E3631", "secondaryBackgroundColor": "#EFE5D7",
    "borderColor": "#D3C2AA", "primaryColor": "#35443C",
}
_DARK_MAIN = {
    "base": "dark", "primaryColor": "#CF9A82", "backgroundColor": "#0F1215",
    "secondaryBackgroundColor": "#1A2026", "textColor": "#ECEAE5", "borderColor": "#2A3138",
}
_DARK_SIDEBAR = {
    "backgroundColor": "#0B0E11", "textColor": "#ECEAE5", "secondaryBackgroundColor": "#161B20",
    "borderColor": "#22282E", "primaryColor": "#CF9A82",
}
_NATIVE = {
    "Dark": (_DARK_MAIN, _DARK_SIDEBAR),
    "Light": (_LIGHT_MAIN, _LIGHT_SIDEBAR),
    "Mixed": (_LIGHT_MAIN, _DARK_SIDEBAR),
}

# Mode used by the app process; a new browser tab starts in the last chosen mode.
_process_mode = {"value": DEFAULT_MODE}

# Chart colours per mode (Plotly), used by ui/components.py.
_CHART = {
    "dark": {"text": "#ECEAE5", "grid": "#262C33", "plot": "rgba(22,27,32,0.9)", "hover": "#161B20"},
    "light": {"text": "#2E3631", "grid": "#E3D7C6", "plot": "rgba(251,247,241,0.9)", "hover": "white"},
}


def current_mode() -> str:
    try:
        mode = st.session_state.get(_KEY, _process_mode["value"])
    except Exception:  # noqa: BLE001 - no Streamlit session (e.g. unit tests)
        mode = _process_mode["value"]
    return mode if mode in MODES else DEFAULT_MODE


def chart_colors() -> dict[str, str]:
    return _CHART["dark" if current_mode() == "Dark" else "light"]


def sidebar_is_dark() -> bool:
    return current_mode() in ("Dark", "Mixed")


def _apply_native(mode: str) -> bool:
    """Set Streamlit's theme options for `mode`. True if anything changed."""
    main, side = _NATIVE[mode]
    changed = False
    for section, values in (("theme", main), ("theme.sidebar", side)):
        for name, value in values.items():
            key = f"{section}.{name}"
            if st_config.get_option(key) != value:
                st_config.set_option(key, value, "NeuroSeg colour mode")
                changed = True
    return changed


def _on_mode_change() -> None:
    mode = st.session_state.get("ns_theme_picker") or current_mode()
    st.session_state[_KEY] = mode
    _process_mode["value"] = mode


def mode_picker() -> None:
    """Dark / Light / Mixed switch in the sidebar."""
    st.sidebar.segmented_control(
        "Colour mode", MODES, default=current_mode(), key="ns_theme_picker",
        on_change=_on_mode_change, selection_mode="single",
        help="Dark matches the landing page. Mixed keeps light pages with a dark sidebar.",
    )


@st.cache_data(show_spinner=False)
def _css(mode: str) -> str:
    def read(name: str) -> str:
        path = config.ASSETS_DIR / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    css = read("app_fonts.css") + read("styles.css")  # light template theme
    if mode == "Dark":
        css += read("theme_dark.css")
        # The landing page's near-black with a faint square grid.
        css += (
            '[data-testid="stMain"] { background-color: #0F1215;'
            " background-image: linear-gradient(rgba(236,234,229,.035) 1px, transparent 1px),"
            " linear-gradient(90deg, rgba(236,234,229,.035) 1px, transparent 1px);"
            " background-size: 96px 96px, 96px 96px; background-attachment: fixed; }"
        )
        return css
    if mode == "Mixed":
        css += read("theme_mixed.css")
    # Light pages: warm ivory gradient with one sagittal head MRI drawing top-right
    # (drawn for this project, decoration only).
    layers, positions, sizes = [], [], []
    head = config.ASSETS_DIR / "head_mri.svg"
    if head.exists():
        data = base64.b64encode(head.read_bytes()).decode("ascii")
        layers.append(f'url("data:image/svg+xml;base64,{data}")')
        positions.append("right 30px top 70px")
        sizes.append("230px auto")
    layers.append("linear-gradient(165deg, #F7F1E8 0%, #F4EDE3 55%, #ECE2D4 100%)")
    positions.append("0 0")
    sizes.append("100% 100%")
    css += (
        '[data-testid="stMain"] { background-color: #F4EDE3;'
        f" background-image: {', '.join(layers)};"
        f" background-repeat: no-repeat; background-position: {', '.join(positions)};"
        f" background-size: {', '.join(sizes)}; background-attachment: scroll; }}"
    )
    return css


def apply_css() -> None:
    mode = current_mode()
    if _apply_native(mode):
        # Streamlit sends its theme when a run starts; run again so this mode shows.
        st.rerun()
    st.markdown(f"<style>{_css(mode)}</style>", unsafe_allow_html=True)


def logo_path() -> str:
    name = "logo_dark.svg" if sidebar_is_dark() else "logo.svg"
    return str(config.ASSETS_DIR / name)


def page_header(title: str, subtitle: str = "", eyebrow: str = "NeuroSeg") -> None:
    """Consistent header at the top of every page."""
    sub = f'<div class="ns-subtitle">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ns-header"><div class="ns-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="ns-title">{html.escape(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )

"""
Landing page: a cinematic, scroll-driven introduction built around a 3D brain.

The page itself is a small React Three Fiber application (source in
frontend/landing/, built into assets/landing/landing.js), so the app needs no
Node.js at run time. It runs inside a full-screen iframe; its buttons click
hidden Streamlit buttons on this page, which switch to the real app pages.

All MRI pictures on the page come from assets/landing/, produced by
scripts/make_landing_assets.py with NeuroSeg's own pipeline.
"""

from __future__ import annotations

import base64
import json

import streamlit as st
import streamlit.components.v1 as components

import config
from core.pipeline import ALGORITHMS, CLASSICAL

LANDING = config.ASSETS_DIR / "landing"

# Hidden buttons the landing page can press (key suffix -> page file).
TARGETS = {
    "dashboard": "app_pages/dashboard.py",
    "upload": "app_pages/upload.py",
    "preprocessing": "app_pages/preprocessing.py",
    "segmentation": "app_pages/segmentation.py",
    "region_analysis": "app_pages/region_analysis.py",
    "algorithm_comparison": "app_pages/algorithm_comparison.py",
    "research_evaluation": "app_pages/research_evaluation.py",
    "report_generation": "app_pages/report_generation.py",
    "history": "app_pages/history.py",
}


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


@st.cache_data(show_spinner=False)
def _document(stamp: float) -> str:
    """Assemble the self-contained HTML document (cached until an asset changes)."""
    images = {
        p.stem: "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
        for p in sorted(LANDING.glob("*.jpg"))
    }
    info_path = LANDING / "landing_assets.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    demo = info.get("segmentation_demo", {})
    algorithms = []
    for key in CLASSICAL:  # the demo uses the synthetic phantom: classical methods only
        spec = ALGORITHMS[key]
        d = demo.get(key, {})
        algorithms.append({
            "key": key, "label": spec.label, "description": spec.description,
            "color": _hex(config.ALGORITHM_COLORS[key]), "regions": d.get("regions", 0),
            "area_px": d.get("area_px"), "dice": d.get("dice"), "iou": d.get("iou"),
            "sensitivity": d.get("sensitivity"), "specificity": d.get("specificity"),
        })
    data = {"images": images, "algorithms": algorithms, "true_area_px": info.get("true_area_px"),
            "disclaimer": config.DISCLAIMER_TEXT,
            "unet": {"label": ALGORITHMS["unet"].label, "reported_dice": 0.747, "note": config.UNET_REPORTED_RESULT}}
    fonts = LANDING / "fonts.css"  # Cormorant Garamond + Inter, inlined so no internet is needed
    css = (fonts.read_text(encoding="utf-8") if fonts.exists() else "") + (LANDING / "landing.css").read_text(encoding="utf-8")
    js = (LANDING / "landing.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>NeuroSeg</title><style>{css}</style></head><body><div id='root'></div>"
        f"<script>window.NEUROSEG = {payload};</script><script>{js}</script></body></html>"
    )


def main() -> None:
    # Full-screen on this page only: no sidebar or header, the iframe fills the window.
    st.markdown(
        "<style>"
        "[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'], [data-testid='stHeader'] "
        "{ display: none !important; }"
        "[data-testid='stMain'] { background: #0F1215 !important; overflow: hidden !important; }"
        "[data-testid='stMainBlockContainer'] { max-width: 100% !important; padding: 0 !important; margin: 0 !important; }"
        "[data-testid='stMainBlockContainer'] [data-testid='stVerticalBlock'] { gap: 0 !important; }"
        "[data-testid='stMain'] iframe { width: 100vw !important; height: 100vh !important; display: block; border: 0; }"
        ".st-key-ns_nav { position: fixed !important; left: -10000px; top: 0; width: 1px; height: 1px; overflow: hidden; }"
        "</style>",
        unsafe_allow_html=True,
    )
    stamp = max((p.stat().st_mtime for p in LANDING.glob("*") if p.is_file()), default=0.0)
    components.html(_document(stamp), height=900, scrolling=True)
    with st.container(key="ns_nav"):
        for name, page in TARGETS.items():
            with st.container(key=f"ns_go_{name}"):
                if st.button(name, key=f"ns_btn_{name}"):
                    st.switch_page(page)


main()

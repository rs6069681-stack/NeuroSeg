"""Analysis History page: browse, inspect and delete saved analyses (SQLite)."""

from __future__ import annotations

import json

import streamlit as st

from core.metrics import format_metric
from core.pipeline import ALGORITHMS
from ui import state
from ui.components import caption, metric_cards, show_error
from ui.theme import page_header
from ui.workflow import get_db


def _detail(analysis_id: int) -> None:
    db = get_db()
    rec = db.get_analysis(analysis_id)
    if rec is None:
        st.warning("This analysis no longer exists.")
        return
    a, regions, ev = rec["analysis"], rec["regions"], rec["evaluation"]

    st.markdown(f"#### Analysis #{a['id']} · {a['file_name']}")
    st.caption(f"Saved {a['created_at'].replace('T', ' ')} · {a['selection']} · {a['width_px']}×{a['height_px']} px")
    metric_cards([
        ("Algorithm", ALGORITHMS.get(a["algorithm"]).label if a["algorithm"] in ALGORITHMS else a["algorithm"]),
        ("Threshold", f"{a['threshold_used']:.0f}" if a["threshold_used"] is not None else "Local"),
        ("Candidate regions", str(a["region_count"])),
        ("Total area", f"{a['total_area_px']:,} px"),
        ("Processing time", f"{a['processing_ms']:.2f} ms"),
    ])

    cols = st.columns(3)
    for col, (key, title) in zip(cols, [("preprocessed_path", "Preprocessed"), ("mask_path", "Candidate mask"),
                                        ("overlay_path", "Candidates with contours")]):
        path = db.resolve(a.get(key))
        with col:
            caption(title)
            if path is not None and path.exists():
                st.image(str(path), width="stretch")
            else:
                st.caption("File missing on disk.")

    if ev:
        st.markdown("**Evaluation against ground truth**" + (f" ({ev['truth_name']})" if ev.get("truth_name") else ""))
        metric_cards([("Dice", format_metric(ev["dice"])), ("IoU", format_metric(ev["iou"])),
                      ("Sensitivity", format_metric(ev["sensitivity"])),
                      ("Specificity", format_metric(ev["specificity"]))])
    else:
        st.caption("No ground-truth evaluation stored for this analysis.")

    if len(regions):
        st.markdown("**Candidate regions**")
        st.dataframe(regions.drop(columns=["id", "analysis_id"]), hide_index=True, width="stretch")
    with st.expander("All parameters (JSON)"):
        st.code(json.dumps(a["config_json"], indent=2), language="json")

    c1, c2, c3 = st.columns(3)
    report = db.resolve(a.get("report_path"))
    with c1:
        if report is not None and report.exists():
            st.download_button("Download PDF report", report.read_bytes(), file_name=report.name,
                               mime="application/pdf", icon=":material/picture_as_pdf:")
        else:
            st.caption("No PDF yet. Reports are generated from the Report Generation page.")
    with c2:
        original = db.resolve(a.get("original_path"))
        if original is not None and original.exists():
            st.download_button("Download original file", original.read_bytes(), file_name=a["file_name"],
                               icon=":material/download:")
    with c3:
        confirm = st.checkbox("I want to delete this analysis", key=f"confirm_{analysis_id}")
        if st.button("Delete analysis", icon=":material/delete:", disabled=not confirm, key=f"delete_{analysis_id}"):
            try:
                db.delete_analysis(analysis_id)
            except Exception as exc:
                show_error(exc)
                return
            current = state.get(state.ANALYSIS)
            if current is not None and current.saved_id == analysis_id:
                current.saved_id = None  # the session copy is no longer stored
            st.session_state.pop("history_selected", None)
            st.toast(f"Analysis #{analysis_id} deleted", icon=":material/delete:")
            st.rerun()


def main() -> None:
    page_header("Analysis History", "Every saved analysis, stored in SQLite on this computer (data/neuroseg.db).")
    db = get_db()

    f1, f2 = st.columns([1, 2])
    with f1:
        algo = st.selectbox("Algorithm", [""] + list(ALGORITHMS),
                            format_func=lambda k: "All algorithms" if not k else ALGORITHMS[k].label)
    with f2:
        search = st.text_input("File name contains", placeholder="e.g. TCGA")
    df = db.list_analyses(limit=500, algorithm=algo or None, search=search or None)

    if df.empty:
        st.info("No saved analyses yet. Use **Save analysis to history** on the Segmentation page, or generate a report.",
                icon=":material/history:")
        return

    view = df.assign(
        algorithm=df["algorithm"].map(lambda k: ALGORITHMS[k].label if k in ALGORITHMS else k),
        created_at=df["created_at"].str.replace("T", " "),
        has_report=df["has_report"].astype(bool),
    ).rename(columns={
        "id": "ID", "created_at": "Saved", "file_name": "File", "selection": "Slice / channel",
        "algorithm": "Algorithm", "region_count": "Regions", "total_area_px": "Total area (px)",
        "processing_ms": "Time (ms)", "dice": "Dice", "iou": "IoU", "has_report": "PDF",
    })
    st.caption(f"{len(view)} saved analys{'is' if len(view) == 1 else 'es'}. Select a row to see details.")
    event = st.dataframe(
        view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={"Dice": st.column_config.NumberColumn(format="%.3f"),
                       "IoU": st.column_config.NumberColumn(format="%.3f"),
                       "Time (ms)": st.column_config.NumberColumn(format="%.2f")},
        key="history_table",
    )
    rows = event.selection.rows if event is not None else []
    if rows:
        st.session_state["history_selected"] = int(view.iloc[rows[0]]["ID"])
    selected = st.session_state.get("history_selected")
    if selected is not None and selected in set(view["ID"]):
        st.divider()
        _detail(selected)


main()

"""MozzaVID microstructure dashboard: one Streamlit app with linked views over the results.

Launch from the repo root with the project env active:

    streamlit run app/dashboard.py

Four linked tabs (Compare, Distributions, 3D structure, Slice inspector) share a sidebar
selection: picking cheese types filters the charts, and clicking a sample in Compare targets
the 3D and inspector views. The slice inspector runs live Fiji segmentation via fiji_runtime.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run app/dashboard.py` puts the script's own folder (app/) on sys.path, not the
# repo root, so the `app` package is not importable by default. Add the repo root (this
# file's parent's parent) so `from app import ...` resolves regardless of launch directory.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from app import data  # noqa: E402
from app.views import compare, distributions, inspector, structure3d  # noqa: E402

st.set_page_config(page_title="MozzaVID microstructure", layout="wide")


def _sidebar() -> list[str]:
    """Render the shared controls and return the selected cheese types."""
    st.sidebar.title("MozzaVID microstructure")
    st.sidebar.caption("Linked views over the committed segmentation results.")

    all_types = data.cheese_types()
    selected = st.sidebar.multiselect(
        "Cheese types",
        options=all_types,
        default=all_types,
        help="Filters the Compare and Distributions views.",
    )

    sample = st.session_state.get("selected_sample")
    if sample:
        st.sidebar.success(f"Selected sample: {sample}")
        if st.sidebar.button("Clear selection"):
            st.session_state.pop("selected_sample", None)
            st.session_state.pop("selected_cheese_type", None)
            st.rerun()
    else:
        st.sidebar.info("Click a point in Compare to select a sample.")
    return selected


def main() -> None:
    """Route the sidebar selection into the active tab."""
    selected_types = _sidebar()
    st.title("Cheese microstructure explorer")
    st.markdown(data.OVERVIEW)
    tab_compare, tab_dist, tab_3d, tab_inspect = st.tabs(
        ["Compare", "Distributions", "3D structure", "Slice inspector"]
    )
    with tab_compare:
        compare.render(selected_types)
    with tab_dist:
        distributions.render(selected_types)
    with tab_3d:
        structure3d.render()
    with tab_inspect:
        inspector.render()


main()

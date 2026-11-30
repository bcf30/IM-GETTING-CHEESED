"""Distributions view: per-object size histograms, overlaid by cheese type.

Shows the full object-size distribution behind the Compare view's single summary numbers:
each cheese type's objects, by equivalent diameter, as an overlaid histogram. Reads only the
two columns it needs from the ~708k-row per-object table so the first render stays fast.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app import data

# Only these columns are needed here; reading a subset keeps the gzip load light.
_COLUMNS = ("equiv_diameter_um", "cheese_type")


def render(selected_types: list[str]) -> None:
    """Draw overlaid per-object size histograms for the selected cheese types."""
    st.markdown(
        "**The full object-size distribution behind each type.** The Compare view shows one "
        "summary diameter per sample; here every individual object is counted, so you can see "
        "the whole spread, skew and tail, not just the median."
    )
    with st.expander("What this shows"):
        st.markdown(data.METRIC_INFO["median_equiv_diameter_um"]["how"])
        st.markdown(
            "Each object's **equivalent diameter** is the diameter of a sphere with the same "
            "volume. Border-touching objects are included here (unlike the Compare medians), so "
            "the far-right tail holds large, possibly clipped, connected domains."
        )

    objects = data.load_per_object(columns=_COLUMNS)
    if selected_types:
        objects = objects[objects["cheese_type"].isin(selected_types)]
    if objects.empty:
        st.info("No objects match the current cheese-type selection.")
        return

    log_x = st.checkbox(
        "Log size axis",
        value=True,
        help="A log x-axis spreads out the small-object peak; most objects are small.",
    )
    upper = st.slider(
        "Max diameter shown (µm)",
        min_value=50,
        max_value=int(objects["equiv_diameter_um"].max()) + 1,
        value=min(300, int(objects["equiv_diameter_um"].max()) + 1),
        help="Trim the long right tail to see the bulk of the distribution.",
    )
    shown = objects[objects["equiv_diameter_um"] <= upper]

    fig = px.histogram(
        shown.sort_values("cheese_type"),
        x="equiv_diameter_um",
        color="cheese_type",
        nbins=80,
        barmode="overlay",
        opacity=0.55,
        log_x=log_x,
        labels={"equiv_diameter_um": "Equivalent diameter (µm)",
                "cheese_type": "Cheese type"},
    )
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="Cheese type")
    st.plotly_chart(fig, key="distributions_hist")
    st.caption(
        f"{len(shown):,} objects shown (of {len(objects):,} in the selection); "
        f"objects larger than {upper} µm are hidden by the slider."
    )

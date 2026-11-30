"""3D structure view: one sample's objects as a point cloud in physical space.

Renders the objects of the selected sample as a Plotly 3D scatter, positioned by centroid,
sized by equivalent diameter and coloured by whether they touch a volume border. This is the
view the static study figures cannot give: an interrogable layout of the microstructure.

Only the selected sample's objects are loaded into the scene, and a large cloud is downsampled
for display so rotation stays responsive; the full ~708k-row table is never sent to the browser.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app import data

# Columns needed to place and describe each object in 3D.
_COLUMNS = (
    "centroid_x_um", "centroid_y_um", "centroid_z_um",
    "equiv_diameter_um", "touches_border", "volume_id", "sample_id",
)


def render() -> None:
    """Draw the 3D object cloud for the sample in session state, or prompt to pick one."""
    st.markdown(
        "**One sample's microstructure in 3D.** Each marker is a detected object, placed at its "
        "centroid, sized by its equivalent diameter and coloured by whether it reaches the edge "
        "of the scanned volume (edge objects are clipped, so their size is a lower bound). "
        "Rotate and zoom to see how the structures are arranged in space."
    )

    sample_id = st.session_state.get("selected_sample")
    if not sample_id:
        st.info("No sample selected. Click a point in the **Compare** view to choose one.")
        return

    objects = data.load_per_object(columns=_COLUMNS)
    sample_objects = objects[objects["sample_id"] == sample_id]
    if sample_objects.empty:
        st.warning(f"No objects found for sample {sample_id}.")
        return

    sample_objects = _select_volume(sample_objects, sample_id)
    _render_cloud(sample_objects, sample_id)


# Above this many points, a WebGL 3D scatter gets sluggish to rotate, so the cloud is
# downsampled for display (the count caption still reports the true total).
_MAX_POINTS = 4000


def _downsample(objects, limit: int = _MAX_POINTS):
    """Return at most `limit` objects for rendering: the largest by diameter plus a random rest.

    Keeping the largest objects preserves the structures that dominate the view, while a random
    sample of the remainder keeps the overall spatial layout representative. Returns the frame
    unchanged (and `shown == total`) when it already fits.
    """
    if len(objects) <= limit:
        return objects, len(objects)
    keep_large = limit // 2
    largest = objects.nlargest(keep_large, "equiv_diameter_um")
    rest = objects.drop(largest.index).sample(n=limit - keep_large, random_state=0)
    return pd.concat([largest, rest]), len(objects)


def _select_volume(sample_objects, sample_id):
    """Let the user restrict a busy sample to one of its volumes; default is all volumes."""
    volumes = sorted(sample_objects["volume_id"].unique().tolist())
    if len(volumes) <= 1:
        return sample_objects
    choice = st.selectbox(
        f"Volume within {sample_id}",
        options=["All volumes"] + volumes,
        help="A sample has several scanned volumes; view them together or one at a time.",
    )
    if choice == "All volumes":
        return sample_objects
    return sample_objects[sample_objects["volume_id"] == choice]


def _render_cloud(sample_objects, sample_id) -> None:
    """Draw the 3D scatter and a short count caption, downsampling a large cloud for display."""
    shown_objects, total = _downsample(sample_objects)
    fig = px.scatter_3d(
        shown_objects,
        x="centroid_x_um", y="centroid_y_um", z="centroid_z_um",
        size="equiv_diameter_um",
        color="touches_border",
        size_max=24,
        opacity=0.6,
        color_discrete_map={False: "#1f77b4", True: "#d62728"},
        labels={
            "centroid_x_um": "x (µm)", "centroid_y_um": "y (µm)", "centroid_z_um": "z (µm)",
            "touches_border": "Touches border", "equiv_diameter_um": "Equiv. diameter (µm)",
        },
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="Touches border")
    st.plotly_chart(fig, key="structure3d_scatter")
    n_edge = int(sample_objects["touches_border"].sum())
    caption = (
        f"Sample {sample_id}: {total:,} objects "
        f"({n_edge:,} touch a border, shown in red). Marker size scales with equivalent diameter."
    )
    if len(shown_objects) < total:
        caption += (
            f" Showing {len(shown_objects):,} for responsiveness: the largest objects plus a "
            f"random sample of the rest."
        )
    st.caption(caption)

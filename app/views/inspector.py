"""Slice inspector: scrub raw CT slices and overlay a live Fiji segmentation on demand.

Loads one raw 192³ volume for the selected sample and lets the user scrub through Z slices
(instant, no Fiji). A button runs the real segmentation pipeline through `fiji_runtime` and
overlays the resulting mask on the current slice, so the segmentation can be inspected
against the raw data rather than only reading summary numbers.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from app import data, fiji_runtime
from mozzavid import io


def render() -> None:
    """Draw the slice inspector for the selected sample's first (or chosen) volume."""
    st.markdown(
        "**See the raw CT data and the segmentation together.** Pick a volume, scrub through "
        "its slices, then run the real Fiji segmentation to overlay the detected structure "
        "(red) on the raw image. The first segmentation starts the Fiji engine and takes "
        "~15-20 s; later ones take a few seconds."
    )

    sample_id = st.session_state.get("selected_sample")
    if not sample_id:
        st.info("No sample selected. Click a point in the **Compare** view to choose one.")
        return

    volume_path = _pick_volume(sample_id)
    if volume_path is None:
        return

    arr = _load_volume(volume_path)
    z = st.slider("Z slice", 0, arr.shape[0] - 1, arr.shape[0] // 2,
                  help="Scrub through the depth of the volume.")

    result = _maybe_segment(volume_path)
    _show_slice(arr, result, z, sample_id)


def _pick_volume(sample_id: str) -> str | None:
    """Return the file path of the volume to inspect, letting the user choose among the sample's."""
    data_root = st.session_state.get("data_root", str(io.DEFAULT_DATA_ROOT))
    meta = data.load_metadata(data_root)
    rows = meta[meta["sample_id"] == sample_id]
    if rows.empty:
        st.warning(f"No volumes found on disk for sample {sample_id} under `{data_root}`.")
        return None
    volume_ids = rows["volume_id"].tolist()
    choice = st.selectbox(f"Volume in {sample_id}", options=volume_ids,
                          help="Each sample has several scanned volumes.")
    return str(rows.loc[rows["volume_id"] == choice, "path"].iloc[0])


@st.cache_data(show_spinner="Loading volume...")
def _load_volume(path: str) -> np.ndarray:
    """Load and cache a raw volume as a float array (cached per path so scrubbing is instant)."""
    return io.load_tiff(path).astype(np.float32)


def _maybe_segment(volume_path: str):
    """Run the live segmentation when the button is pressed, caching the mask per volume path.

    The mask is stored in session state keyed by path, so toggling slices does not re-run Fiji
    and switching volumes clears the stale overlay.
    """
    if st.session_state.get("segmented_path") != volume_path:
        # A different volume is in view than the last segmentation; drop the stale mask.
        st.session_state.pop("segmented_mask", None)
        st.session_state.pop("segmented_path", None)

    if st.button("Segment this volume with Fiji", type="primary"):
        with st.spinner("Segmenting in Fiji..."):
            result = fiji_runtime.segment_volume(volume_path)
        st.session_state["segmented_mask"] = result.mask
        st.session_state["segmented_path"] = volume_path
        st.session_state["segmented_fraction"] = result.foreground_fraction
        st.session_state["segmented_seconds"] = result.seconds

    if st.session_state.get("segmented_path") == volume_path:
        return st.session_state.get("segmented_mask")
    return None


def _show_slice(arr: np.ndarray, mask, z: int, sample_id: str) -> None:
    """Render the chosen Z slice as grayscale, with the mask overlaid in red when present."""
    raw = arr[z]
    rgb = _to_rgb(raw)
    if mask is not None:
        rgb = _overlay_mask(rgb, mask[z])
    st.image(rgb, caption=f"{sample_id} — slice z={z}", clamp=True, channels="RGB",
             use_container_width=True)

    if mask is not None:
        frac = st.session_state.get("segmented_fraction")
        secs = st.session_state.get("segmented_seconds")
        st.caption(
            f"Segmented foreground fraction (whole volume): {frac:.4f}; "
            f"computed in {secs:.1f} s. Red overlay marks the detected structure on this slice."
        )
    else:
        st.caption("Raw slice. Press the button above to overlay the Fiji segmentation.")


def _to_rgb(raw: np.ndarray) -> np.ndarray:
    """Scale a single-channel slice to an 8-bit RGB image by its own min-max range."""
    lo, hi = float(raw.min()), float(raw.max())
    norm = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
    gray = (norm * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    """Blend a red tint into the RGB slice where the mask is true (50% opacity)."""
    out = rgb.copy()
    sel = mask_slice.astype(bool)
    red = np.array([220, 40, 40], dtype=np.float32)
    out[sel] = (0.5 * out[sel] + 0.5 * red).astype(np.uint8)
    return out

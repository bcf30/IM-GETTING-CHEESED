"""The dashboard's only gateway to live Fiji: a cached JVM and a serialised segmenter.

Mirrors `mozzavid/fiji.py`'s "only module that touches the JVM" rule for the app side. The
JVM is a process-level singleton: it can start only once per process, `imagej.init` costs
~15-20 s, and it cannot be restarted. Streamlit reruns the script on every interaction, so
the gateway is created under `@st.cache_resource` to survive reruns and pay start-up once.

JPype is not thread-safe for concurrent calls, so `segment_volume` holds a module-level lock.
Because both the cached gateway and the lock live at module scope, they are shared across all
Streamlit sessions on this server: a second segmentation (even from another browser tab or
session) blocks until the first finishes, including the one-time ~15-20 s JVM start. That is
the intended behaviour for a local single-user tool; it is not built for concurrent users.
"""

from __future__ import annotations

import threading

import numpy as np
import streamlit as st

from mozzavid import fiji, io, pipeline

# Serialises all JVM-touching work; see module docstring.
_FIJI_LOCK = threading.Lock()


@st.cache_resource(show_spinner="Starting Fiji (first time only, ~15-20 s)...")
def _gateway():
    """Start the headless ImageJ gateway once and cache it for the session.

    Calling `fiji.get_ij()` both initialises the JVM and runs the constant checks. The return
    value is cached by Streamlit, so later reruns reuse the same gateway and the same JVM.
    """
    return fiji.get_ij()


def ensure_started() -> None:
    """Force the JVM to start now (so a later segmentation is not the first to pay start-up)."""
    with _FIJI_LOCK:
        _gateway()


def segment_volume(path: str) -> pipeline.VolumeResult:
    """Load the TIFF at `path` and run the full denoise -> segment -> cleanup -> measure chain.

    Uses the pipeline's own defaults (otsu, sigma 1.5, min_size 50, DEFAULT_INVERT) and the
    canonical voxel size, so the dashboard's live result matches a committed pipeline run. The
    JVM is ensured started and the call is serialised under the lock.

    The returned `VolumeResult.mask` is the only large array kept; the caller must not retain
    further references beyond the currently displayed slice (the pipeline's cleanup already
    closes the intermediate Fiji label images, so no JVM-side leak remains).
    """
    with _FIJI_LOCK:
        _gateway()  # ensure the JVM is up inside the lock
        arr = io.load_tiff(path)
        return pipeline.process_volume(
            arr,
            voxel_size_um=io.VOXEL_SIZE_UM,
            method=pipeline.DEFAULT_METHOD,
            sigma=pipeline.DEFAULT_SIGMA,
            min_size=pipeline.DEFAULT_MIN_SIZE,
            invert=pipeline.DEFAULT_INVERT,
        )

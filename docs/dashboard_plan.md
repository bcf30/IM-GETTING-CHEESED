# Dashboard build plan

Interactive Streamlit dashboard over the MozzaVID microstructure results. One app, several
linked views, with a live Fiji path to segment any volume on demand.

## Locked decisions

- **Scope:** reusable tool (not a one-off presentation). Harden caching, sampling, error handling.
- **Fiji:** runs live in the app for on-demand segmentation (not cached masks only).
- **UI:** Streamlit + Plotly, both pinned in `environment.yml` (`streamlit=1.67.0`, `plotly=7.2.0`),
  installed in the `mozzavid` conda env. No extra dependency for click events (native
  `st.plotly_chart(on_select=...)`).
- **Linking:** click-to-jump in v1. Clicking a point writes `selected_sample` /
  `selected_cheese_type` into `st.session_state`; other views follow.
- **Single-user, local:** one JVM, one process. Serialize Fiji calls; do not harden for
  multi-user/server use.

## Launch

From the repo root (where `.streamlit/config.toml` lives, so the email prompt is skipped):

```powershell
conda run -n mozzavid streamlit run app/dashboard.py
```

The server runs in the foreground and does not exit on its own; stop with `Ctrl+C`. The CLI
cannot render the page (no browser); open the URL in a browser to use it.

## File layout

```
app/
  __init__.py
  dashboard.py        # entry: sys.path shim, sidebar (shared selection), overview, tab router
  data.py             # cached loaders + METRIC_INFO/OVERVIEW/STATS_NOTE text + stats parser
  fiji_runtime.py     # (step 4) @st.cache_resource JVM gateway + locked process_volume wrapper
  views/
    __init__.py
    compare.py        # DONE
    distributions.py  # step 3
    structure3d.py    # step 3
    inspector.py      # step 4
.streamlit/
  config.toml         # headless=true, gatherUsageStats=false (skips first-run email prompt)
```

The app reuses `mozzavid.io`, `mozzavid.aggregate`, `mozzavid.pipeline` as a library and reads
`results/*`. It changes no pipeline/stats/io logic and touches none of the spec's 80 tasks.
`fiji_runtime.py` is the only app file allowed to reach the JVM, mirroring `fiji.py`'s
"only gateway" rule.

## Status

### Done — step 1-2: setup + Compare view
- `environment.yml` pins + env install verified; `on_select` confirmed on Streamlit 1.67.
- `data.py`: cached loaders for `per_sample_summary.csv`, `per_object_metrics.csv.gz` (optional
  `columns=` to read only needed columns), `anova_results.txt` parser (`MetricStats`), metadata.
  `METRIC_INFO`, `OVERVIEW`, `STATS_NOTE` explanatory text written to match the definitions in
  `mozzavid/measure.py` and `mozzavid/aggregate.py`.
- `compare.py`: four per-type **strip** plots (strip, not box, so each point carries `sample_id`
  as `customdata` and is reliably clickable), KW/epsilon² annotation per metric, overview +
  per-metric "What this measures" expanders, click-to-jump into session state.
- Fixes applied: `sys.path` shim for `streamlit run` (`ModuleNotFoundError: app`); removed a
  redundant `st.rerun()` that could loop; `.streamlit/config.toml` to skip the email prompt.
- Verified via `streamlit.testing.v1.AppTest`: no exceptions, all four metrics render, parsed
  stats match `anova_results.txt` exactly, overview/intro/expanders present.
- **Unverified:** the click-to-jump round-trip visually (AppTest cannot synthesize a Plotly
  point click). Confirmed working manually by the user.

## Remaining

### Step 3 — Distributions + 3D structure (pure-data, no Fiji)

**`views/distributions.py`**
- Overlaid / ridgeline histograms of per-object `equiv_diameter_um`, filtered to the sidebar's
  selected cheese types.
- Source: the 708k-row `per_object_metrics.csv.gz`. Load **once**, cached, read only
  `equiv_diameter_um` + `cheese_type` (via `load_per_object(columns=...)`) to keep first render
  fast. Falls back to narrower columns if load time stalls.
- Reuse `data.METRIC_INFO["median_equiv_diameter_um"]` / `d50_um` wording for the explanation.

**`views/structure3d.py`**
- Plotly 3D scatter of one selected sample's objects: position from
  `centroid_{x,y,z}_um`, marker size from `equiv_diameter_um`, colour by `touches_border`.
- Target the sample in `st.session_state["selected_sample"]`; show a prompt if none selected.
- **Cap to the selected sample** (a few thousand points). Never load all 708k points into the
  browser scene; if "all objects" is ever wanted, sample or aggregate server-side.
- This is the "not boring" payoff view that the static figures cannot do.

**Wiring:** add two tabs in `dashboard.py` (`Distributions`, `3D structure`). Selecting types in
the sidebar filters Distributions; selecting a sample (click in Compare, or 3D-view picker)
targets the 3D view.

### Step 4 — Fiji slice inspector (the risky part, done last)

**`views/inspector.py`**
- Load one raw 192³ volume via `io.load_tiff` for the selected sample; Z-slider to scrub
  slices (instant, no Fiji).
- A **"Segment this volume"** button runs the live Fiji path through `fiji_runtime` and overlays
  the resulting mask on the current slice.

**`fiji_runtime.py`**
- `@st.cache_resource` around the ImageJ gateway so the JVM starts **once** and survives
  Streamlit reruns (the JVM is a process-level singleton: starts once per process, ~15-20 s,
  cannot restart — see `mozzavid/fiji.py` lines 85-87 and design "Process-level state").
- A module-level lock serialising `process_volume` calls (JPype is not thread-safe for
  concurrent calls; two tabs segmenting at once must not race).
- Leak discipline carries over automatically: the H8 fix lives inside `segment.cleanup` /
  `measure.extract`, so `process_volume` is already leak-safe. The app must not hold references
  to masks beyond the currently displayed result.

**UX honesty:** first segmentation pays ~15-20 s JVM boot + ~3.6 s/volume. Show a spinner and
say so. Not hideable; it is the cost of real Fiji.

### Step 5 — Docs — DONE
- README `## interactive dashboard` section: launch command, the launch-from-repo-root
  requirement (so `.streamlit/config.toml` skips the email prompt), the four views, the
  "first segmentation is slow" note, and the single-user caveat.

## Risks / falsification checkpoints

- **JVM-in-Streamlit:** if `@st.cache_resource` + lock does not hold the singleton across reruns,
  the first segmentation works and the second crashes with a JPype "JVM already started/shut
  down" error. Test: two consecutive segmentations in one session must both succeed. If they do
  not, the resource caching is wrong, not the pipeline.
- **708k-row load time:** if the gzip read stalls the first Distributions render, restrict to the
  needed columns (already the plan) or pre-aggregate.
- **3D point budget:** keep 3D to one sample's objects; never the full per-object table.
- **Click-to-jump identity:** points match on `sample_id` carried in `customdata`. If a click
  misbehaves, that mapping is the first thing to harden.

## Out of scope (will not do)

- No changes to `mozzavid/` pipeline, stats, or io logic.
- No re-running the batch pipeline or regenerating `results/`.
- No multi-user / server hardening.
- No raw-voxel 3D volume rendering (napari territory); the 3D view is object-centroid scatter,
  which the committed data already supports.

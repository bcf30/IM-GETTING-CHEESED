structural analysis of different cheese types using imageJ on the MozzaVID dataset

![Representative Volumes](figures/montage_representative_volumes.png)
![Segmentation Examples](figures/segmentation_examples.png)
![Size Distribution by Cheese Type](figures/size_distribution_by_type.png)
![Porosity Comparisons](figures/porosity_comparison.png)
![Synthetic Discrimination](figures/synthetic_discrimination.png)

- Samples summarised: 149
- Voxel size: 4.4 µm (0.55 µm raw × 8 downscale; isotropic, verified)
- Gaussian sigma: 1.5 voxels (6.6 µm)
- Min object size: 50 voxels (4259 µm³)
- Threshold: otsu, invert=True

## interactive dashboard

An interactive Streamlit app over the committed results, with four linked views and a live
Fiji segmentation path. Run it from the repo root with the project env:

```powershell
conda run -n mozzavid streamlit run app/dashboard.py
```

Then open the printed URL (default http://localhost:8501) in a browser. The server runs in the
foreground and does not exit on its own; stop it with `Ctrl+C`.

- **Launch from the repo root.** Streamlit reads `.streamlit/config.toml` from the current
  directory; that config skips the first-run email prompt, which otherwise stalls the app under
  `conda run`. Launching from elsewhere reintroduces the prompt.
- **Views.** *Compare* (per-type strip plots of the four metrics, click a point to select a
  sample), *Distributions* (per-object size histograms), *3D structure* (the selected sample's
  objects as a rotatable point cloud), *Slice inspector* (scrub raw CT slices and overlay a live
  Fiji segmentation).
- **First segmentation is slow.** The *Slice inspector*'s "Segment this volume" button starts
  the Fiji JVM on first use (~15-20 s) and then segments the volume (~3-5 s). Later segmentations
  in the same session reuse the warm JVM and take only the per-volume time.
- **Single user, local.** One JVM runs per app process and segmentation calls are serialised, so
  the dashboard is a local single-user tool, not a multi-user server.


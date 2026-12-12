"""Synthetic sphere-packing volumes and the measurement benchmark.

`generate` is pure numpy and never imports `mozzavid.fiji`. `benchmark` reaches Fiji only
through `pipeline.process_volume`, so the measurement chain is identical to the dataset path.
The benchmark needs no dataset, so a reviewer can validate the chain against ground truth.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage
import scipy.stats

from mozzavid import aggregate, pipeline, visualize

log = logging.getLogger(__name__)

SYNTHETIC_SHAPE: tuple[int, int, int] = (96, 96, 96)
SYNTHETIC_TARGET_FRACTION: float = 0.15
SYNTHETIC_VOXEL_SIZE_UM: float = 1.0
SYNTHETIC_SIGMA_VOXELS: float = 1.0
SYNTHETIC_MIN_SIZE_VOXELS: int = 20
# (mean radius µm, coefficient of variation) per kind.
SYNTHETIC_RADIUS_PARAMS: dict = {"heterogeneous": (15.0, 0.6), "homogeneous": (3.0, 0.15)}
FG_LEVEL: float = 0.8
BG_LEVEL: float = 0.3
NOISE_SD: float = 0.05
MAX_PLACEMENT_TRIES: int = 2000
_KINDS: tuple[str, ...] = ("heterogeneous", "homogeneous")
_BENCH_METRICS: tuple[str, ...] = ("median_equiv_diameter_um", "objects_per_mm3")


def generate(kind: str, shape=SYNTHETIC_SHAPE, seed: int = 0,
             target_fraction: float = SYNTHETIC_TARGET_FRACTION) -> np.ndarray:
    """Return a float32 volume of non-overlapping bright spheres with lognormal radii.

    Spheres lie fully inside the volume and never touch (r+1 rejection), so the ground-truth
    count is known. Foreground is rendered at 0.8, background at 0.3, with added Gaussian noise.
    `(kind, shape, seed)` gives a bit-identical array.
    """
    if not 0.0 < target_fraction < 0.5:
        raise ValueError(f"target_fraction must be in (0, 0.5), got {target_fraction}")
    return _render(_ground_truth_mask(kind, tuple(shape), seed, target_fraction), seed)


def _render(mask: np.ndarray, seed: int) -> np.ndarray:
    """Render a ground-truth mask as a noisy float32 image in [0,1]."""
    rng = np.random.default_rng(seed + 1)  # separate stream for the pixel noise
    noisy = np.where(mask, FG_LEVEL, BG_LEVEL) + rng.normal(0.0, NOISE_SD, mask.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def _ground_truth_mask(kind: str, shape: tuple, seed: int, target_fraction: float) -> np.ndarray:
    """Return the boolean union of pairwise non-touching, fully interior spheres.

    Used by `generate` for the image and by `_bench_row` for the ground-truth size moments.
    Deterministic in `seed`; stops at `target_fraction` or on placement exhaustion (logged).
    The foreground count is tracked as spheres are painted, because recomputing `mask.mean()`
    after each of ~1000 small spheres rescans the whole volume every time.
    """
    rng = np.random.default_rng(seed)
    mean_um, cv = SYNTHETIC_RADIUS_PARAMS[kind]
    mask = np.zeros(shape, dtype=bool)
    filled = 0
    while filled / mask.size < target_fraction:
        painted = _place_sphere_if_free(mask, _draw_radius(rng, mean_um, cv, shape), rng)
        if painted == 0:
            log.warning("sphere placement exhausted at fraction %.4f (target %.4f)",
                        filled / mask.size, target_fraction)
            break
        filled += painted
    return mask


def _draw_radius(rng: np.random.Generator, mean_um: float, cv: float, shape: tuple) -> float:
    """Draw one lognormal radius in voxels, clipped to [1.5, min(shape)/4]."""
    sigma_ln = np.sqrt(np.log(1.0 + cv**2))
    mu_ln = np.log(mean_um) - sigma_ln**2 / 2.0
    radius_um = rng.lognormal(mu_ln, sigma_ln)
    radius_vox = radius_um / SYNTHETIC_VOXEL_SIZE_UM
    return float(np.clip(radius_vox, 1.5, min(shape) / 4.0))


def _place_sphere_if_free(mask: np.ndarray, radius: float, rng: np.random.Generator) -> int:
    """Try to add one fully-interior, non-touching sphere; return the voxels painted.

    A candidate centre is drawn so the sphere fits inside the volume, and the sphere is
    rejected if any voxel within `radius + 1` of the centre is already foreground. Returns 0
    when no free position is found within MAX_PLACEMENT_TRIES.
    """
    low = int(np.ceil(radius))
    highs = [dim - low - 1 for dim in mask.shape]
    if any(high < low for high in highs):
        return 0
    for _ in range(MAX_PLACEMENT_TRIES):
        centre = np.array([rng.integers(low, high + 1) for high in highs])
        if _sphere_is_free(mask, centre, radius):
            return _paint_sphere(mask, centre, radius)
    return 0


def _sphere_is_free(mask: np.ndarray, centre: np.ndarray, radius: float) -> bool:
    """True if no existing foreground voxel lies within `radius + 1` of `centre`."""
    region, offset = _local_region(mask, centre, radius + 1.0)
    if not region.any():
        return True
    distances = _distance_field(region.shape, centre - offset)
    return not region[distances <= radius + 1.0].any()


def _paint_sphere(mask: np.ndarray, centre: np.ndarray, radius: float) -> int:
    """Set to True every voxel within `radius` of `centre`; return how many were newly set."""
    region, offset = _local_region(mask, centre, radius)
    inside = _distance_field(region.shape, centre - offset) <= radius
    newly_set = int(np.count_nonzero(inside & ~region))
    region[inside] = True
    return newly_set


def _local_region(mask: np.ndarray, centre: np.ndarray, reach: float):
    """Return a writable view of the box around `centre` with half-width `reach` and its origin."""
    reach_int = int(np.ceil(reach))
    low = np.maximum(centre - reach_int, 0)
    high = np.minimum(centre + reach_int + 1, mask.shape)
    view = mask[low[0]:high[0], low[1]:high[1], low[2]:high[2]]
    return view, low


def _distance_field(shape: tuple, centre: np.ndarray) -> np.ndarray:
    """Return the Euclidean distance from `centre` to each voxel of a box of the given shape."""
    grids = np.ogrid[tuple(slice(0, dim) for dim in shape)]
    return np.sqrt(sum((grid - centre[axis]) ** 2 for axis, grid in enumerate(grids)))


def benchmark(n_samples: int = 20, seed: int = 0, output_dir=None) -> pd.DataFrame:
    """Run the Fiji chain on `n_samples` volumes per kind and Welch-test the two kinds.

    Per-volume seeds are drawn deterministically from `seed`. Each volume goes through
    `pipeline.process_volume` with the synthetic parameters. Writes the discrimination figure
    when `output_dir` is given. No Data_Root access.
    """
    seeds = np.random.default_rng(seed).integers(0, 2**31, size=2 * n_samples)
    kinds = [kind for kind in _KINDS for _ in range(n_samples)]
    bench = pd.DataFrame([_bench_row(kind, int(s)) for kind, s in zip(kinds, seeds)])
    pvalues = {m: float(scipy.stats.ttest_ind(*_split(bench, m), equal_var=False).pvalue)
               for m in _BENCH_METRICS}
    if output_dir is not None:
        visualize.synthetic_discrimination(bench, pvalues, Path(output_dir) / visualize.FIG_SYNTHETIC)
    return bench


def _bench_row(kind: str, seed: int) -> dict:
    """Process one synthetic volume and return its measured and ground-truth summary row.

    The ground-truth mask is built once and rendered here, equivalent to `generate(kind, seed)`,
    so the costly sphere placement is not repeated just to recover the truth.
    """
    truth = _ground_truth_mask(kind, SYNTHETIC_SHAPE, seed, SYNTHETIC_TARGET_FRACTION)
    arr = _render(truth, seed)
    result = pipeline.process_volume(arr, SYNTHETIC_VOXEL_SIZE_UM, "otsu", SYNTHETIC_SIGMA_VOXELS,
                                     SYNTHETIC_MIN_SIZE_VOXELS, invert=False)
    analyzed = float(np.prod(arr.shape)) * SYNTHETIC_VOXEL_SIZE_UM**3
    summary = aggregate.summarize(result.objects, kind, kind, analyzed)
    return {"kind": kind, "seed": seed,
            "median_equiv_diameter_um": summary["median_equiv_diameter_um"],
            "objects_per_mm3": summary["objects_per_mm3"],
            "true_median_um": _true_median_diameter(truth),
            "achieved_fraction": float(truth.mean())}


def _true_median_diameter(mask: np.ndarray) -> float:
    """Return the ground-truth median equivalent diameter from the known sphere radii.

    Recomputing per-sphere radii is avoided by labelling the mask: each non-touching sphere is
    one component, and its equivalent diameter follows from its voxel count.
    """
    labels, count = scipy.ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if count == 0:
        return float("nan")
    voxel_counts = np.bincount(labels.ravel())[1:]
    volumes = voxel_counts * SYNTHETIC_VOXEL_SIZE_UM**3
    diameters = (6.0 * volumes / np.pi) ** (1 / 3)
    return float(np.median(diameters))


def _split(bench: pd.DataFrame, metric: str) -> tuple:
    """Return the metric values of the two kinds as a (heterogeneous, homogeneous) tuple."""
    return tuple(bench.loc[bench["kind"] == kind, metric].dropna().to_numpy() for kind in _KINDS)

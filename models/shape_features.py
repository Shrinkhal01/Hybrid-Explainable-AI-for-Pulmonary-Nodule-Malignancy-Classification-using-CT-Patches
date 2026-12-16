"""
models/shape_features.py -- measure the nodule from the CT patch itself (numpy only, no radiologist input).

Phase 8, rung 1 ("B: Bar"). The 3 radiologist ratings (diameter, calcification, texture) are
circular: the same readers gave the label. These features are measured by code from the 1 mm
patch, so a model that uses them is "image only" in the honest sense.

How the nodule is found (a "flood fill from the centre"):
  1. HU = patch * 1400 - 1000 (patches are windowed to [-1000, 400] HU and scaled to [0, 1])
  2. tissue mask = HU > -500 (solid and part-solid nodule tissue)
  3. opening (erode then dilate, 1 voxel) cuts thin vessels and pleura bridges
     If nothing is found at the centre, retry in this order: no opening (tiny nodules the opening
     erased), then HU > -700 with and without opening (ground-glass nodules, -750 to -450 HU).
     On the 703 training nodules the -500 HU rule alone missed 49 (34 of them ground-glass).
  4. seed = mask voxels within 3 mm of the centre (else the nearest within 6 mm)
  5. grow the seed through the mask inside balls of radius r = 3, 4, ... 15 mm and pick r by
     "stop when the cup is full":
       - plateau: if the volume grows < 15% from r to r+2, the nodule is complete -> use r+2
       - otherwise (nodule glued to the wall or a vessel, the fill keeps leaking): use the largest
         r where the region still fills >= FILL_FRAC of the ball (a compact blob, not a wall)
     Without step 5 a wall-attached 6.7 mm nodule measured 22.7 mm (26-sample check).
  6. give back the 1-voxel surface layer the opening shaved off (only tissue voxels touching R)

Features (all from the grown region R, 1 mm voxels):
  meas_found            1 if a region was found at the centre, else 0 (all other features 0)
  meas_ggo              1 if the nodule was only found at the ground-glass level (-700 HU)
  meas_log_volume       log(1 + voxels in R)                       [log mm^3]
  meas_diameter_mm      diameter of the sphere with the same volume
  meas_major_axis_mm    longest axis: 2 * sqrt(5 * largest variance of R's coordinates)
  meas_elongation       sqrt(smallest / largest variance)          (1 = round, -> 0 = flat/thin)
  meas_sphericity       pi^(1/3) (6V)^(2/3) / surface              (voxel faces; relative, not exact)
  meas_mean_hu          mean HU inside R
  meas_std_hu           HU spread inside R
  meas_solid_pct        % of R above -300 HU
  meas_margin_contrast  mean HU in R minus mean HU of a 2 mm shell around R
  meas_contact_pct      % of R's 1-voxel outer border that is other tissue (> -500 HU), e.g. the chest
                        wall or a vessel (0 = free-floating in lung, high = attached)
"""
from __future__ import annotations

from typing import Dict

import numpy as np

HU_MIN, HU_RANGE = -1000.0, 1400.0
TISSUE_HU, GGO_HU, SOLID_HU = -500.0, -700.0, -300.0
SEED_MM, SEED_FALLBACK_MM, LIMIT_MM, SHELL_MM = 3.0, 6.0, 15, 2
PLATEAU_GROWTH, FILL_FRAC = 1.15, 0.6   # FILL_FRAC chosen on the TRAIN split only (pipelines/06_shape_features.py)

SHAPE_COLS = ["meas_found", "meas_ggo", "meas_log_volume", "meas_diameter_mm", "meas_major_axis_mm", "meas_elongation",
              "meas_sphericity", "meas_mean_hu", "meas_std_hu", "meas_solid_pct", "meas_margin_contrast",
              "meas_contact_pct"]


def _shift(a: np.ndarray, axis: int, step: int) -> np.ndarray:
    """a moved by one voxel along an axis, padded with False (no wrap-around)."""
    out = np.zeros_like(a)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if step > 0:
        src[axis], dst[axis] = slice(0, -1), slice(1, None)
    else:
        src[axis], dst[axis] = slice(1, None), slice(0, -1)
    out[tuple(dst)] = a[tuple(src)]
    return out


def dilate(a: np.ndarray) -> np.ndarray:
    """6-neighbour binary dilation by one voxel."""
    out = a.copy()
    for ax in range(3):
        out |= _shift(a, ax, 1) | _shift(a, ax, -1)
    return out


def erode(a: np.ndarray) -> np.ndarray:
    """6-neighbour binary erosion by one voxel (outside the patch counts as background)."""
    out = a.copy()
    for ax in range(3):
        out &= _shift(a, ax, 1) & _shift(a, ax, -1)
    return out


def grow(seed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Flood fill: every voxel of `allowed` connected (6-neighbour) to `seed`."""
    region = seed & allowed
    while True:
        nxt = dilate(region) & allowed
        if nxt.sum() == region.sum():
            return region
        region = nxt


def _seed(tissue: np.ndarray, dist: np.ndarray) -> np.ndarray | None:
    """Tissue voxels within 3 mm of the centre, else the single nearest one within 6 mm, else None."""
    seed = tissue & (dist <= SEED_MM)
    if seed.any():
        return seed
    near = tissue & (dist <= SEED_FALLBACK_MM)
    if not near.any():
        return None
    idx = np.argwhere(near)
    seed = np.zeros_like(tissue)
    seed[tuple(idx[int(np.argmin(dist[near]))])] = True
    return seed


def nodule_region(patch: np.ndarray, fill_frac: float = FILL_FRAC, return_level: bool = False):
    """Boolean mask of the nodule grown from the patch centre (see the module docstring).
    With return_level=True also returns the HU level that found it (-500, -700, or None)."""
    n = patch.shape[0]
    c = (n - 1) / 2.0
    hu = patch.astype(np.float64) * HU_RANGE + HU_MIN
    ax = np.arange(n) - c
    dist = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    seed = None
    for level in (TISSUE_HU, GGO_HU):
        raw = hu > level
        for tissue in (dilate(erode(raw)), raw):        # opened first, raw if the opening erased it
            seed = _seed(tissue, dist)
            if seed is not None:
                break
        if seed is not None:
            break
    if seed is None:
        empty = np.zeros(hu.shape, dtype=bool)
        return (empty, None) if return_level else empty
    r0 = max(3, int(np.ceil(dist[seed].max())))         # an off-centre seed needs a bigger first ball
    regions = {r: grow(seed, tissue & (dist <= r)) for r in range(r0, LIMIT_MM + 1)}
    vol = {r: int(m.sum()) for r, m in regions.items()}
    chosen = None
    for r in range(r0, LIMIT_MM - 1):                   # plateau = the whole nodule is inside
        if vol[r + 2] < PLATEAU_GROWTH * vol[r]:
            chosen = regions[r + 2]
            break
    if chosen is None:
        compact = [r for r in regions if vol[r] >= fill_frac * 4 / 3 * np.pi * r ** 3]
        chosen = regions[max(compact)] if compact else regions[r0]
    region = chosen | (dilate(chosen) & raw)            # step 6: restore the shaved surface
    return (region, level) if return_level else region


def measure(patch: np.ndarray, fill_frac: float = FILL_FRAC) -> Dict[str, float]:
    """The 12 measured features of one 32^3 patch (values in [0, 1], 1 mm voxels)."""
    region, level = nodule_region(patch, fill_frac, return_level=True)
    v = int(region.sum())
    if v == 0:
        return {k: 0.0 for k in SHAPE_COLS}
    n = patch.shape[0]
    c = (n - 1) / 2.0
    hu = patch.astype(np.float64) * HU_RANGE + HU_MIN
    pts = np.argwhere(region).astype(np.float64)
    if v >= 4:
        eig = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1].clip(min=1e-6)
    else:
        eig = np.array([1 / 12.0] * 3)                  # a single voxel's own spread
    faces = sum(int(np.abs(np.diff(np.pad(region, 1).astype(np.int8), axis=a)).sum()) for a in range(3))
    shell = region.copy()
    for _ in range(SHELL_MM):
        shell = dilate(shell)
    shell &= ~region
    inside = hu[region]
    border = dilate(region) & ~region
    return {
        "meas_found": 1.0,
        "meas_ggo": float(level == GGO_HU),
        "meas_log_volume": float(np.log1p(v)),
        "meas_diameter_mm": float((6.0 * v / np.pi) ** (1 / 3)),
        "meas_major_axis_mm": float(2.0 * np.sqrt(5.0 * eig[0])),
        "meas_elongation": float(np.sqrt(eig[2] / eig[0])),
        "meas_sphericity": float(np.pi ** (1 / 3) * (6.0 * v) ** (2 / 3) / max(faces, 1)),
        "meas_mean_hu": float(inside.mean()),
        "meas_std_hu": float(inside.std()),
        "meas_solid_pct": float(100.0 * (inside > SOLID_HU).mean()),
        "meas_margin_contrast": float(inside.mean() - (hu[shell].mean() if shell.any() else HU_MIN)),
        "meas_contact_pct": float(100.0 * (hu[border] > level).mean()) if border.any() else 0.0,
    }

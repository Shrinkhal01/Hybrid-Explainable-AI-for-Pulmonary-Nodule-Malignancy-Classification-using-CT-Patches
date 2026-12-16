"""Phase 8 rung 1: the code-measured nodule features must recover known shapes.

    python -m pytest tests/test_shape_features.py -v      (numpy only)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.shape_features import SHAPE_COLS, measure, nodule_region  # noqa: E402

N, C = 32, 15.5
AX = np.arange(N) - C


def hu_to_patch(hu):
    return ((np.clip(hu, -1000, 400) + 1000) / 1400).astype(np.float32)


def ellipsoid(a, b, c, hu=0.0, background=-850.0):
    """A solid ellipsoid with semi-axes a, b, c mm at the centre of a lung-like background."""
    d = (AX[:, None, None] / a) ** 2 + (AX[None, :, None] / b) ** 2 + (AX[None, None, :] / c) ** 2
    vol = np.full((N, N, N), background)
    vol[d <= 1] = hu
    return hu_to_patch(vol)


def test_ball_of_10mm_is_measured_as_about_10mm():
    m = measure(ellipsoid(5, 5, 5))
    assert m["meas_found"] == 1.0
    assert m["meas_diameter_mm"] == pytest.approx(10.0, abs=1.0)
    assert m["meas_elongation"] > 0.9
    assert m["meas_mean_hu"] == pytest.approx(0.0, abs=1.0)
    assert m["meas_margin_contrast"] > 700      # nodule (0 HU) vs lung (-850 HU)


def test_flat_ellipsoid_is_elongated():
    m = measure(ellipsoid(2.5, 7, 7))
    assert m["meas_elongation"] < 0.5
    assert m["meas_major_axis_mm"] == pytest.approx(14.0, abs=2.0)


def test_thin_vessel_does_not_count_as_nodule():
    """A 2 mm 'vessel' running through the patch is cut by the opening -> only the ball remains."""
    vol = np.full((N, N, N), -850.0)
    d = np.sqrt(AX[:, None, None] ** 2 + AX[None, :, None] ** 2 + AX[None, None, :] ** 2)
    vol[d <= 4] = 0.0
    vol[15:17, 15:17, :] = 0.0                    # vessel 2 x 2 mm, 32 mm long
    m = measure(hu_to_patch(vol))
    assert m["meas_diameter_mm"] == pytest.approx(8.0, abs=1.5)


def test_wall_attached_nodule_is_cut_from_the_wall():
    """A 10 mm nodule glued to a solid wall: 'stop when the cup is full' keeps the wall out,
    and contact_pct shows the nodule touches other tissue (a free-floating one scores ~0)."""
    vol = np.full((N, N, N), -850.0)
    d = np.sqrt(AX[:, None, None] ** 2 + AX[None, :, None] ** 2 + AX[None, None, :] ** 2)
    vol[d <= 5] = 0.0
    vol[:, :, 20:] = 40.0                         # chest wall from 4.5 mm off-centre
    m = measure(hu_to_patch(vol))
    assert m["meas_diameter_mm"] == pytest.approx(10.0, abs=1.5)     # before the fix: the wall was included
    assert m["meas_contact_pct"] > 5
    assert measure(ellipsoid(5, 5, 5))["meas_contact_pct"] == pytest.approx(0.0, abs=0.5)


def test_ground_glass_nodule_is_found_at_the_lower_level():
    """A 12 mm ground-glass ball (-650 HU) is invisible at -500 HU; the -700 HU retry finds it.
    Before the fix, 34 of the 49 missed training nodules were ground-glass like this."""
    m = measure(ellipsoid(6, 6, 6, hu=-650.0))
    assert m["meas_found"] == 1.0 and m["meas_ggo"] == 1.0
    assert m["meas_diameter_mm"] == pytest.approx(12.0, abs=1.5)
    assert m["meas_solid_pct"] == 0.0
    assert measure(ellipsoid(6, 6, 6))["meas_ggo"] == 0.0       # a solid ball stays at -500 HU


def test_tiny_nodule_erased_by_the_opening_is_still_found():
    """A 3 mm nodule (2x2x2 voxels) disappears after erode+dilate; the raw-mask retry keeps it."""
    m = measure(ellipsoid(1.5, 1.5, 1.5))
    assert m["meas_found"] == 1.0 and m["meas_ggo"] == 0.0
    assert m["meas_diameter_mm"] == pytest.approx(2.5, abs=1.0)


def test_off_centre_nodule_is_found():
    """Seed 4-6 mm from the centre: the first ball must be big enough to contain the seed
    (before the fix 10 training nodules came back empty because the 3 mm ball held no seed)."""
    vol = np.full((N, N, N), -850.0)
    d = np.sqrt((AX[:, None, None] - 5) ** 2 + AX[None, :, None] ** 2 + AX[None, None, :] ** 2)
    vol[d <= 1.5] = 0.0                           # 3 mm nodule centred 5 mm off the patch centre
    m = measure(hu_to_patch(vol))
    assert m["meas_found"] == 1.0
    assert m["meas_diameter_mm"] == pytest.approx(2.5, abs=1.0)


def test_empty_lung_finds_nothing():
    m = measure(hu_to_patch(np.full((N, N, N), -850.0)))
    assert m["meas_found"] == 0.0 and set(m) == set(SHAPE_COLS)

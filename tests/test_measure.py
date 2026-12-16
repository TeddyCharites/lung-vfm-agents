import numpy as np
import pytest

from lungvfm.models import measure

SPACING = (0.5, 0.5, 2.0)  # x, y, z


def sphere(radius_mm):
    z = (np.arange(21) - 10) * SPACING[2]
    y = (np.arange(81) - 40) * SPACING[1]
    x = (np.arange(81) - 40) * SPACING[0]
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return xx**2 + yy**2 + zz**2 <= radius_mm**2


def test_sphere_diameters_and_volume():
    mask = sphere(10)
    long_axis, short_axis = measure.axial_diameters(mask, SPACING)
    assert long_axis == pytest.approx(20, abs=0.6)
    assert short_axis == pytest.approx(20, abs=1.0)
    assert mask.sum() * np.prod(SPACING) == pytest.approx(4 / 3 * np.pi * 1000, rel=0.05)
    assert measure.outside_box_fraction(mask, measure.mask_to_box(mask)) == 0


def test_lobe_is_unknown_without_majority():
    mask = np.ones((1, 1, 4), dtype=bool)
    names = {1: "LUL", 2: "LLL"}
    assert measure.majority_lobe(mask, None, names) == "unknown"
    assert measure.majority_lobe(mask, np.array([[[1, 1, 2, 2]]]), names) == "unknown"
    assert measure.majority_lobe(mask, np.array([[[1, 1, 1, 2]]]), names) == "LUL"

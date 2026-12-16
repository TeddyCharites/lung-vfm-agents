import numpy as np
import pytest

from lungvfm.models import measure
from lungvfm.schemas import Box3D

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


def test_box_iou():
    a = Box3D(start=(0, 0, 0), end=(4, 4, 4))
    assert measure.box_iou(a, a) == 1
    assert measure.box_iou(a, Box3D(start=(2, 0, 0), end=(6, 4, 4))) == pytest.approx(1 / 3)
    assert measure.box_iou(a, Box3D(start=(4, 0, 0), end=(8, 4, 4))) == 0


@pytest.mark.parametrize(("width", "long_axis"), [(1, 1.0), (2, 2.0), (5, 5.0)])
def test_degenerate_masks(width, long_axis):
    mask = np.zeros((1, 8, 8), dtype=bool)
    mask[0, 3, :width] = True
    assert measure.axial_diameters(mask, (1, 1, 1)) == (long_axis, 1.0)

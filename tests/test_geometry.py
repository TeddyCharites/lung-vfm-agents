import numpy as np
import pytest
import SimpleITK as sitk

from lungvfm.io.geometry import (
    image_world_to_voxel,
    voxel_to_array_index,
    voxel_to_world,
    world_to_voxel,
)

# Rotation of 30 degrees about z combined with a flipped y axis: far from the identity
ANGLE = np.deg2rad(30)
DIRECTION = (np.cos(ANGLE), -np.sin(ANGLE), 0, -np.sin(ANGLE), -np.cos(ANGLE), 0, 0, 0, 1)


def make_image(blob_world=None):
    array = np.zeros((20, 30, 40), dtype=np.float32)  # (z, y, x)
    image = sitk.GetImageFromArray(array)
    image.SetOrigin((-50.0, 20.0, 100.0))
    image.SetSpacing((0.7, 0.8, 2.5))
    image.SetDirection(DIRECTION)
    if blob_world is not None:
        z, y, x = voxel_to_array_index(image_world_to_voxel(image, blob_world))
        array[z, y, x] = 1000
        marked = sitk.GetImageFromArray(array)
        marked.CopyInformation(image)
        return marked
    return image


def test_matches_simpleitk():
    image = make_image()
    index = (12.0, 7.0, 5.0)
    expected = image.TransformContinuousIndexToPhysicalPoint(index)
    got = voxel_to_world(index, image.GetOrigin(), image.GetSpacing(), image.GetDirection())
    assert np.allclose(got, expected)
    back = image_world_to_voxel(image, expected)
    assert np.allclose(back, index)


def test_round_trip_random_points():
    rng = np.random.default_rng(0)
    for _ in range(20):
        index = rng.uniform(0, 30, size=3)
        world = voxel_to_world(index, (1, 2, 3), (0.5, 0.5, 1.5), DIRECTION)
        assert np.allclose(world_to_voxel(world, (1, 2, 3), (0.5, 0.5, 1.5), DIRECTION), index)


def test_array_index_is_zyx():
    assert voxel_to_array_index((12.2, 7.0, 4.6)) == (5, 7, 12)


def test_blob_lands_on_the_right_voxel():
    # world point of voxel (x=12, y=7, z=5) in an oblique image
    probe = make_image()
    world = probe.TransformIndexToPhysicalPoint((12, 7, 5))
    marked = make_image(world)
    array = sitk.GetArrayFromImage(marked)
    assert array[5, 7, 12] == 1000
    assert array.sum() == 1000


def test_singular_direction_rejected():
    with pytest.raises(ValueError):
        world_to_voxel((0, 0, 0), (0, 0, 0), (1, 1, 1), (0,) * 9)

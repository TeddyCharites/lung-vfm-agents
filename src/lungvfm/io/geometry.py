"""Convert between world coordinates (mm) and voxel indices.

SimpleITK stores an image with an origin, spacing and a 3x3 direction matrix (row-major, 9 numbers):
    world = origin + direction @ (spacing * index)
Index order is (x, y, z). NumPy arrays from sitk.GetArrayFromImage are (z, y, x), so use
`voxel_to_array_index` before indexing an array. Getting this wrong puts nodules in the wrong place.
"""

from collections.abc import Sequence

import numpy as np
import SimpleITK as sitk


def _matrix(direction: Sequence[float]) -> np.ndarray:
    matrix = np.asarray(direction, dtype=float).reshape(3, 3)
    if abs(np.linalg.det(matrix)) < 1e-6:
        raise ValueError("Direction matrix is singular.")
    return matrix


def voxel_to_world(
    index: Sequence[float],
    origin: Sequence[float],
    spacing: Sequence[float],
    direction: Sequence[float],
) -> np.ndarray:
    """Continuous voxel index (x, y, z) -> world point (mm)."""
    scaled = np.asarray(spacing, dtype=float) * np.asarray(index, dtype=float)
    return np.asarray(origin, dtype=float) + _matrix(direction) @ scaled


def world_to_voxel(
    point: Sequence[float],
    origin: Sequence[float],
    spacing: Sequence[float],
    direction: Sequence[float],
) -> np.ndarray:
    """World point (mm) -> continuous voxel index (x, y, z). Inverse of `voxel_to_world`."""
    offset = np.asarray(point, dtype=float) - np.asarray(origin, dtype=float)
    return np.linalg.solve(_matrix(direction), offset) / np.asarray(spacing, dtype=float)


def image_world_to_voxel(image: sitk.Image, point: Sequence[float]) -> np.ndarray:
    return world_to_voxel(point, image.GetOrigin(), image.GetSpacing(), image.GetDirection())


def image_voxel_to_world(image: sitk.Image, index: Sequence[float]) -> np.ndarray:
    return voxel_to_world(index, image.GetOrigin(), image.GetSpacing(), image.GetDirection())


def voxel_to_array_index(index: Sequence[float]) -> tuple[int, int, int]:
    """Rounded (x, y, z) voxel index -> (z, y, x) index into a NumPy array."""
    x, y, z = (int(round(float(v))) for v in index)
    return z, y, x

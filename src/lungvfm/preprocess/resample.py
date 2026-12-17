"""Resampling and HU windowing helpers that each model calls itself.

The stored case image keeps its original spacing. A model that needs another spacing calls
`resample_image` once, from the original, so small nodules are interpolated only one time.
"""

from collections.abc import Sequence

import numpy as np
import SimpleITK as sitk

AIR_HU = -1024


def resample_image(
    image: sitk.Image,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    *,
    is_mask: bool = False,
) -> sitk.Image:
    """Resample to `spacing` (mm, x y z) over the same physical extent.

    Images use linear interpolation (voxels outside the original grid become -1024 HU); masks use
    nearest neighbour so labels stay integers. Going to a coarser grid does not low-pass filter
    first, so call it with the finest spacing a model really needs.
    """
    new_spacing = tuple(float(s) for s in spacing)
    old_spacing, old_size = image.GetSpacing(), image.GetSize()
    new_size = [
        max(1, int(round(n * o / s)))
        for n, o, s in zip(old_size, old_spacing, new_spacing, strict=True)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    # ITK origins are voxel centres: shift by half the spacing difference so the new grid covers
    # the same physical extent (voxel edges stay aligned), with no sub-voxel drift.
    shift = 0.5 * (np.asarray(new_spacing) - np.asarray(old_spacing))
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    resampler.SetOutputOrigin(tuple(np.asarray(image.GetOrigin()) + direction @ shift))
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0 if is_mask else AIR_HU)
    resampler.SetOutputPixelType(image.GetPixelID())
    return resampler.Execute(image)


def window_hu(array: np.ndarray, low: float, high: float, *, normalize: bool = False) -> np.ndarray:
    """Clip HU to [low, high]; with normalize=True also scale to [0, 1] (float32).

    Each model picks its own window (for example lung -1350..150, soft tissue -160..240), which is
    why the stored image is never clipped.
    """
    if not low < high:
        raise ValueError("window_hu needs low < high.")
    clipped = np.clip(array, low, high)
    if normalize:
        return ((clipped.astype(np.float32) - low) / (high - low)).astype(np.float32)
    return clipped

"""Plausibility check of the HU scale of a case (guards against mis-calibrated scans).

Some scans (seen in OSIC) store pixel values shifted by about -1000 with RescaleIntercept 0, so
every tissue looks 1000 HU too dark. Reading is correct (value = stored * slope + intercept), the
file itself is wrong, and the clamp at -1024 then hides it. These two checks make it visible.
"""

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

LUNG_MEDIAN_RANGE = (-950.0, -600.0)  # healthy and moderately diseased lung parenchyma
MAX_CLAMPED_FOV_FRACTION = 0.20  # clamped voxels inside the inscribed ellipse (design choice)
MIN_LUNG_VOXELS = 1000  # a smaller "lung" mask says nothing about the HU scale


@dataclass
class HuCheck:
    suspect: bool = False
    lung_median_hu: float | None = None
    reasons: list[str] = field(default_factory=list)


def check_hu(
    image: sitk.Image, lung_mask: sitk.Image | None, clamped_fov_fraction: float
) -> HuCheck:
    """Flag a case if the clamped share is too high or the lung median HU is implausible."""
    result = HuCheck()
    if clamped_fov_fraction > MAX_CLAMPED_FOV_FRACTION:
        result.suspect = True
        result.reasons.append(
            f"hu_suspect: {clamped_fov_fraction:.0%} of voxels inside the field of view were below "
            f"-1024 HU (limit {MAX_CLAMPED_FOV_FRACTION:.0%})"
        )
    if lung_mask is not None:
        inside = sitk.GetArrayViewFromImage(image)[sitk.GetArrayViewFromImage(lung_mask) > 0]
        if inside.size >= MIN_LUNG_VOXELS:
            result.lung_median_hu = round(float(np.median(inside)), 1)
            low, high = LUNG_MEDIAN_RANGE
            if not low <= result.lung_median_hu <= high:
                result.suspect = True
                result.reasons.append(
                    f"hu_suspect: median HU in the lung mask is {result.lung_median_hu} "
                    f"(expected between {low:.0f} and {high:.0f})"
                )
    return result

"""Minimal NIfTI reading and writing. DICOM and MHD support arrive in step W1-2."""

from pathlib import Path

import numpy as np
import SimpleITK as sitk


def read_image(path: Path) -> sitk.Image:
    """Read an image and reorient it to LPS so array axes mean the same for every case."""
    return sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")


def write_image(image: sitk.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)


def array_to_image(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """Wrap a (z, y, x) array with the geometry of the reference image."""
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image

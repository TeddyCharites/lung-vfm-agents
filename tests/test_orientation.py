"""Axial slices use the radiology convention: the patient's right is on the left of the screen.

Patient side comes from nibabel, whose world frame is RAS (+x right, +y anterior), so the
check does not rely on how SimpleITK or the synthetic generator name their axes.
"""

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from lungvfm.agents.graph import CaseRunner
from lungvfm.synthetic import mark_synthetic
from lungvfm.ui.render import render_slice


@pytest.mark.parametrize("stored_orientation", ["LPS", "RAS", "LAI"])
def test_right_lung_nodule_is_labelled_right_and_shown_on_the_left(
    settings, synthetic_ct, tmp_path, stored_orientation
):
    upload = tmp_path / "upload.nii.gz"
    reoriented = sitk.DICOMOrient(sitk.ReadImage(str(synthetic_ct)), stored_orientation)
    mark_synthetic(reoriented)  # reorienting drops the header note
    sitk.WriteImage(reoriented, str(upload))
    state = CaseRunner(settings).start(upload)

    nii = nib.load(synthetic_ct.parent / "nodules.nii.gz")
    labels = np.asanyarray(nii.dataobj)
    image_path = state["preprocess"]["image_path"]
    sides = set()
    for finding in state["findings"]:
        voxels = np.argwhere(labels == finding["values"]["id"])  # (i, j, k)
        x_ras, y_ras, _ = nib.affines.apply_affine(nii.affine, voxels).mean(axis=0)
        index = int(round(voxels[:, 2].mean()))
        rgb = render_slice(image_path, state["model_outputs"], index).astype(int)
        rows, columns = np.nonzero(rgb[..., 0] - rgb[..., 1] > 50)  # red nodule overlay
        height, width = rgb.shape[:2]

        on_patient_right = x_ras > 0
        sides.add(on_patient_right)
        assert finding["values"]["lobe"].startswith("R" if on_patient_right else "L")
        assert (columns.mean() < width / 2) == on_patient_right
        if abs(y_ras) > 10:  # anterior is at the top of the screen
            assert (rows.mean() < height / 2) == (y_ras > 0)

    assert sides == {True, False}  # both lungs were exercised

import json

import numpy as np
import SimpleITK as sitk

from lungvfm.synthetic import find_truth, make_synthetic_ct


def _array(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def test_volume_and_truth(synthetic_ct):
    image = sitk.ReadImage(str(synthetic_ct))
    assert image.GetSize() == (128, 128, 96)
    assert image.GetPixelID() == sitk.sitkInt16
    ct = sitk.GetArrayFromImage(image)
    assert ct.min() >= -1100 and ct.max() <= 200

    folder = synthetic_ct.parent
    nodules, lungs = _array(folder / "nodules.nii.gz"), _array(folder / "lungs.nii.gz")
    assert set(np.unique(nodules)) == {0, 1, 2, 3}
    assert (lungs[nodules > 0] > 0).all()

    truth = json.loads((folder / "truth.json").read_text())
    for nodule in truth["nodules"]:
        index = image.TransformPhysicalPointToIndex(nodule["center_world_mm"])
        assert nodules[index[2], index[1], index[0]] == nodule["id"]


def test_same_seed_same_volume(tmp_path):
    a = make_synthetic_ct(tmp_path / "a", seed=1)
    b = make_synthetic_ct(tmp_path / "b", seed=1)
    np.testing.assert_array_equal(_array(a), _array(b))


def test_truth_found_only_for_matching_image(synthetic_ct):
    image = sitk.ReadImage(str(synthetic_ct))
    assert find_truth(image, synthetic_ct.parent) == synthetic_ct.parent
    other = image + 1
    assert find_truth(other, synthetic_ct.parent) is None

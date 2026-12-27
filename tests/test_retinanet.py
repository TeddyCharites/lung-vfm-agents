import numpy as np
import pytest
import SimpleITK as sitk
import torch

from lungvfm import tools
from lungvfm.agents.graph import CaseRunner
from lungvfm.io.geometry import image_voxel_to_world
from lungvfm.models import retinanet
from lungvfm.models.measure import mask_to_box
from lungvfm.tool_io import ToolInput


def _image_with_block(orientation: str):
    """Air volume with a bright block; returns the image and the block centre in LPS mm."""
    array = np.full((40, 64, 80), -1000, dtype=np.float32)  # (z, y, x)
    array[10:20, 20:36, 50:62] = 300
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.8, 0.7, 2.0))
    image.SetOrigin((-30.0, -25.0, -100.0))
    centre = image_voxel_to_world(image, (55.5, 27.5, 14.5))
    return sitk.DICOMOrient(image, orientation), np.asarray(centre)


@pytest.mark.parametrize("orientation", ["LPS", "RAS", "LAI"])
def test_boxes_come_back_in_lps_mm_and_input_voxels(orientation):
    image, centre = _image_with_block(orientation)
    tensor = retinanet.preprocess(image)
    bright = np.argwhere(tensor[0].numpy() > 0.5)  # block in model voxels (RAS, resampled)
    box = np.r_[bright.min(axis=0) - 0.5, bright.max(axis=0) + 0.5]

    (found, size), = retinanet.boxes_to_lps(box, np.asarray(tensor.affine, float))  # fmt: skip

    np.testing.assert_allclose(found, centre, atol=1.0)
    np.testing.assert_allclose(size, (12 * 0.8, 16 * 0.7, 10 * 2.0), atol=1.5)
    mask = sitk.GetArrayFromImage(image) > 0
    voxels, expected = retinanet.to_voxel_box(image, found, size), mask_to_box(mask)
    np.testing.assert_allclose(voxels.start, expected.start, atol=1)
    np.testing.assert_allclose(voxels.end, expected.end, atol=1)


def test_box_outside_the_image_is_dropped():
    image, _ = _image_with_block("LPS")
    assert retinanet.to_voxel_box(image, (500.0, 500.0, 500.0), (5.0, 5.0, 5.0)) is None


def test_anchor_centres_follow_the_bundle_convention():
    generator = retinanet.build_detector().anchor_generator
    strides = [[torch.tensor(s) for s in level] for level in ((4, 4, 2), (8, 8, 4), (16, 16, 8))]
    levels = generator.grid_anchors([[2, 2, 2]] * 3, strides)
    for anchors, stride in zip(levels, strides, strict=True):
        centres = (anchors[:, :3] + anchors[:, 3:]) / 2
        assert centres[0].tolist() == [0, 0, 0]
        assert centres[-1].tolist() == [float(s) for s in stride]  # grid index (1, 1, 1)


def test_reported_boxes_are_thresholded_and_numbered_by_score():
    image, centre = _image_with_block("LPS")
    raw = [retinanet.RawBox(tuple(centre), (8.0, 8.0, 8.0), s) for s in (0.6, 0.2, 0.9)]
    boxes = retinanet.nodule_boxes(image, raw, 0.5)
    assert [(b.id, b.detector_score) for b in boxes] == [(1, 0.9), (2, 0.6)]
    assert boxes[0].center_mm == pytest.approx(tuple(centre))


def test_version_names_unknown_weights():
    assert retinanet.model_info(retinanet.WEIGHTS_SHA256).version.startswith("0.6.11+sha256:")
    assert retinanet.model_info("0" * 64).version.startswith("unknown+")


def test_smaller_patch_after_out_of_memory_is_remembered():
    model = object.__new__(retinanet.RetinaNetModel)
    model.device, model._fitting_patch = torch.device("cpu"), None
    tried = []

    def infer(data, patch):
        tried.append(patch)
        if patch[0] > 384:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return {"box": torch.zeros(0, 6), "label_scores": torch.zeros(0)}, None

    model._infer = infer
    image, _ = _image_with_block("LPS")

    assert model.detect(image).patch_size == (384, 384, 160)
    tried.clear()
    model.detect(image)
    assert tried == [(384, 384, 160)]


class FakeModel:
    """Stands in for loaded weights: one box in the middle of the image."""

    def __init__(self, models_dir, device):
        pass

    def detect(self, image):
        centre = image_voxel_to_world(image, [(n - 1) / 2 for n in image.GetSize()])
        box = retinanet.RawBox(tuple(centre), (6.0, 6.0, 6.0), 0.99)  # above the locked threshold
        return retinanet.Detection([box], (384, 384, 160), None, 1.0)


def _plain_case(tmp_path):
    path = tmp_path / "real.nii.gz"
    sitk.WriteImage(sitk.Image(32, 32, 16, sitk.sitkInt16) - 800, str(path))
    return path


def test_no_weights_means_model_unavailable(tmp_path):
    inp = ToolInput(study_id="s", image_path=_plain_case(tmp_path), output_dir=tmp_path,
                    truth_root=tmp_path, models_dir=tmp_path / "none")  # fmt: skip
    result = tools.run_tool("detect_nodules", inp)
    assert result.status == "model_unavailable" and result.boxes == []
    assert result.model.name == "retinanet3d"


def test_case_without_synthetic_flag_runs_the_real_detector(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(retinanet, "RetinaNetModel", FakeModel)
    monkeypatch.setattr(retinanet, "file_sha256", lambda path: retinanet.WEIGHTS_SHA256)

    state = CaseRunner(settings).start(_plain_case(tmp_path))

    detection = state["model_outputs"]["detect_nodules"]
    assert state["preprocess"]["synthetic"] is False
    assert detection["status"] == "ok" and detection["model"]["name"] == "retinanet3d"
    assert detection["patch_size"] == [384, 384, 160] and len(detection["boxes"]) == 1
    # no segmentation model yet: the box is flagged, no measurement is made up
    assert state["findings"] == []
    assert "box_without_mask" in {f["code"] for f in state["uncertainty_flags"]}


def test_synthetic_flag_selects_the_stub(settings, synthetic_ct, monkeypatch):
    monkeypatch.setattr(retinanet, "RetinaNetModel", None)  # must not be touched
    state = CaseRunner(settings).start(synthetic_ct)
    assert state["preprocess"]["synthetic"] is True
    assert state["model_outputs"]["detect_nodules"]["model"]["name"] == "retinanet3d-stub"


def test_same_voxels_without_the_flag_are_not_treated_as_synthetic(settings, synthetic_ct,
                                                                   tmp_path):  # fmt: skip
    image = sitk.ReadImage(str(synthetic_ct))
    for key in ("ITK_FileNotes", "descrip"):
        if image.HasMetaDataKey(key):
            image.EraseMetaData(key)
    copy = tmp_path / "unflagged.nii.gz"
    sitk.WriteImage(image, str(copy))

    state = CaseRunner(settings).start(copy)

    assert {o["status"] for o in state["model_outputs"].values()} == {"model_unavailable"}

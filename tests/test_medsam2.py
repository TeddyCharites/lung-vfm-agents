import numpy as np
import pytest
import SimpleITK as sitk
import torch

from lungvfm import tools
from lungvfm.models import medsam2
from lungvfm.schemas import Box3D, Nodule, NoduleBox
from lungvfm.tool_io import NoduleSegmentInput


class FakePredictor:
    """Marks the prompt box on the key slice and its neighbours, plus a blob far away."""

    def __init__(self, reach=1, far_blob=True):
        self.reach, self.far_blob = reach, far_blob
        self.seen = []

    def init_state(self, frames, height, width):
        self.seen.append(tuple(frames.shape))
        return {"depth": len(frames), "shape": (height, width)}

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, box):
        inference_state["key"], inference_state["box"] = frame_idx, box

    def propagate_in_video(self, state, reverse=False):
        x0, y0, x1, y1 = (int(v) for v in state["box"])
        for step in range(self.reach + 1):
            index = state["key"] - step if reverse else state["key"] + step
            logits = torch.full((1, 1, *state["shape"]), -1.0)
            logits[0, 0, y0 : y1 + 1, x0 : x1 + 1] = 1.0
            if self.far_blob and step == 0:
                logits[0, 0, -3:, -3:] = 1.0
            yield index, [1], logits

    def reset_state(self, state):
        state.pop("key", None)


BOX = Box3D(start=(10, 12, 8), end=(20, 22, 11))


def test_prompt_is_the_middle_slice_with_inclusive_corners():
    key, prompt = medsam2.key_slice_prompt(BOX)
    assert key == 9
    assert prompt.tolist() == [10, 12, 19, 21]
    assert medsam2.slice_range(BOX, depth=100) == (3, 16)  # margin: at least 5 slices
    assert medsam2.slice_range(BOX, depth=12) == (3, 12)


def test_slices_are_windowed_resized_and_normalised():
    ct = np.stack([np.full((32, 48), -2000), np.full((32, 48), 1000)])
    frames = medsam2.prepare_slices(ct)
    assert frames.shape == (2, 3, medsam2.IMAGE_SIZE, medsam2.IMAGE_SIZE)
    mean, std = medsam2.IMAGENET_MEAN[0], medsam2.IMAGENET_STD[0]
    assert frames[0, 0].max().item() == pytest.approx((0 - mean) / std, abs=1e-5)
    assert frames[1, 0].min().item() == pytest.approx((1 - mean) / std, abs=1e-5)


def test_mask_is_propagated_both_ways_and_leaks_are_dropped():
    predictor = FakePredictor(reach=1)
    mask = medsam2.segment_box(predictor, np.full((20, 64, 64), -800), BOX)
    assert predictor.seen == [(13, 3, medsam2.IMAGE_SIZE, medsam2.IMAGE_SIZE)]
    assert np.flatnonzero(mask.any(axis=(1, 2))).tolist() == [8, 9, 10]  # full-volume indices
    assert mask.sum() == 3 * 10 * 10  # the far blob is gone
    assert not mask[:, -3:, -3:].any()


def test_a_mask_that_does_not_touch_the_box_is_empty():
    mask = np.zeros((20, 64, 64), bool)
    mask[1, 1, 1] = True
    assert not medsam2.keep_prompted_component(mask, BOX).any()


def _input(tmp_path, boxes, **fields):
    ct = sitk.GetImageFromArray(np.full((20, 64, 64), -800, np.int16))
    ct.SetSpacing((0.5, 0.5, 2.0))
    sitk.WriteImage(ct, str(tmp_path / "image.nii.gz"))
    base = {"study_id": "s", "image_path": tmp_path / "image.nii.gz", "output_dir": tmp_path,
            "truth_root": tmp_path, "models_dir": tmp_path / "models", "boxes": boxes}  # fmt: skip
    return NoduleSegmentInput(**(base | fields))


def test_without_weights_the_tool_is_unavailable_and_empty(tmp_path):
    for boxes in ([], [NoduleBox(id=1, box=BOX)]):
        result = tools.segment_nodule_medsam2(_input(tmp_path, boxes))
        assert result.status == "model_unavailable" and result.nodules == []
        assert result.mask_path is None and result.model.version == "unavailable"
    assert tools.segment_nodule_medsam2(_input(tmp_path, [], models_dir=None)).status == (
        "model_unavailable"
    )


def test_code_at_another_commit_is_refused(tmp_path):
    source = medsam2.source_dir(tmp_path)
    source.mkdir(parents=True)
    (source / medsam2.COMMIT_FILE).write_text("0" * 40)
    medsam2.weights_path(tmp_path).write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="pinned commit"):
        medsam2.build_predictor(tmp_path, "cpu")


def test_tool_measures_each_box_and_names_the_model(tmp_path, monkeypatch):
    class FakeModel(medsam2.MedSam2Model):
        def __init__(self, models_dir, device="cpu"):
            self.device = device
            self.predictor = FakePredictor(reach=1, far_blob=False)
            self.info = medsam2.model_info(medsam2.CHECKPOINT_SHA256)

    monkeypatch.setattr(medsam2, "MedSam2Model", FakeModel)
    other = Box3D(start=(40, 40, 8), end=(48, 48, 11))
    boxes = [NoduleBox(id=1, box=BOX, detector_score=0.9), NoduleBox(id=2, box=other)]
    result = tools.segment_nodule_medsam2(_input(tmp_path, boxes))

    assert result.status == "ok" and [n.id for n in result.nodules] == [1, 2]
    assert medsam2.CHECKPOINT in result.model.version
    first = result.nodules[0]
    assert first.volume_mm3 == pytest.approx(300 * 0.5 * 0.5 * 2.0)
    assert first.mean_hu == -800 and first.lobe == "unknown"
    assert first.mask_box_iou == 1.0 and first.detector_score == 0.9
    assert first.nodule_type == "not_assessed"
    mask = sitk.GetArrayFromImage(sitk.ReadImage(result.mask_path))
    assert set(np.unique(mask)) == {0, 1, 2}


def test_nodule_type_defaults_to_not_assessed_and_is_restricted():
    fields = {"id": 1, "box_source": "d", "diameter_mm": 1, "mean_diameter_mm": 1,
              "volume_mm3": 1, "mean_hu": 1, "lobe": "unknown", "mask_box_iou": 1,
              "mask_outside_box_fraction": 0}  # fmt: skip
    assert Nodule(**fields).nodule_type == "not_assessed"
    with pytest.raises(ValueError):
        Nodule(**fields, nodule_type="benign")


def test_no_boxes_is_ok_only_with_weights_and_pinned_code(tmp_path):
    weights = medsam2.weights_path(tmp_path / "models")
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    assert tools.segment_nodule_medsam2(_input(tmp_path, [])).status == "model_unavailable"
    source = medsam2.source_dir(tmp_path / "models")
    source.mkdir()
    (source / medsam2.COMMIT_FILE).write_text(medsam2.CODE_COMMIT)
    result = tools.segment_nodule_medsam2(_input(tmp_path, []))
    assert result.status == "ok" and "unknown-weights" in result.model.version

import numpy as np
import pytest
import SimpleITK as sitk
import tn1_nodule as tn1

from lungvfm.config import VerifierThresholds
from lungvfm.schemas import Box3D, NoduleBox

SPACING = (1.0, 1.0, 2.0)


def cube(x0, x1, shape=(10, 40, 40)):
    mask = np.zeros(shape, bool)
    mask[3:6, x0:x1, x0:x1] = True
    return mask


def test_consensus_needs_three_readers():
    masks = [cube(10, 20), cube(10, 20), cube(10, 18), cube(10, 14)]
    assert (tn1.consensus(masks) == cube(10, 18)).all()
    assert not tn1.consensus(masks[:2]).any()


def test_dice_and_box_diameter():
    assert tn1.dice(cube(10, 20), cube(10, 20)) == 1.0
    assert tn1.dice(cube(10, 20), cube(20, 30)) == 0.0
    assert tn1.dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 0.0
    box = Box3D(start=(0, 0, 0), end=(10, 20, 3))
    assert tn1.box_diameter(box, (0.5, 0.5, 2.0)) == pytest.approx(7.5)


def test_hu_baseline_keeps_the_largest_region_inside_the_box():
    ct = np.full((10, 40, 40), -900)
    ct[3:6, 10:20, 10:20] = 0  # nodule
    ct[4, 24, 24] = 0  # speck inside the box
    ct[4, 35, 35] = 0  # outside the box
    mask = tn1.hu_mask(ct, Box3D(start=(8, 8, 2), end=(28, 28, 8)), -400)
    assert (mask == cube(10, 20)).all()
    assert not tn1.hu_mask(ct, Box3D(start=(0, 0, 0), end=(5, 5, 2)), -400).any()


def test_boxes_match_one_nodule_each_in_score_order():
    truths = [cube(10, 20)]
    centres = [[14.5, 14.5, 4], [15, 15, 4], [35, 35, 4]]
    assert tn1.match_boxes(centres, truths, SPACING) == {0: 0}


def _slice(z, orientation=(1, 0, 0, 0, 1, 0)):
    return {"position": np.array([-10.0, -20.0, z]), "orientation": np.array(orientation, float),
            "spacing": np.array([0.5, 0.5])}  # fmt: skip


def _image(flip=False):
    image = sitk.GetImageFromArray(np.zeros((5, 40, 40), np.int16))
    image.SetSpacing((0.5, 0.5, 2.0))
    image.SetOrigin((-10.0, -20.0, 0.0))
    return sitk.DICOMOrient(image, "RPS") if flip else image


def _square(row0, row1, col0, col1):
    return [[row0, col0], [row0, col1], [row1, col1], [row1, col0]]


def test_outline_is_not_part_of_the_nodule_and_exclusions_cut_holes():
    slices = [_slice(z) for z in (0, 2, 4, 6, 8)]
    outer = {"z": 4.0, "inclusion": True, "points": _square(10, 20, 5, 25)}
    hole = {"z": 4.0, "inclusion": False, "points": _square(12, 18, 8, 14)}
    mask = tn1.reader_mask({"contours": [hole, outer]}, slices, _image())
    assert np.flatnonzero(mask.any(axis=(1, 2))).tolist() == [2]
    assert not mask[2, 10, 10] and mask[2, 11, 6] and mask[2, 19, 24]  # (row, column)
    assert not mask[2, 15, 11]  # inside the hole
    assert mask[2].sum() < 9 * 19


def test_outlines_follow_the_physical_position_after_reorientation():
    slices = [_slice(z) for z in (0, 2, 4, 6, 8)]
    contour = {"z": 4.0, "inclusion": True, "points": _square(10, 20, 2, 8)}
    plain = tn1.reader_mask({"contours": [contour]}, slices, _image())
    flipped = tn1.reader_mask({"contours": [contour]}, slices, _image(flip=True))
    assert plain.sum() > 0 and (flipped == plain[:, :, ::-1]).all()


def _case():
    ct = np.full((10, 40, 40), -850)
    ct[cube(10, 20)] = 0
    boxes = [NoduleBox(id=1, box=Box3D(start=(9, 9, 3), end=(21, 21, 6))),
             NoduleBox(id=2, box=Box3D(start=(30, 30, 3), end=(36, 36, 6)))]  # fmt: skip
    readers = [{"masks": [cube(10, 20)] * 3, "textures": [5, 5, 4]},
               {"masks": [cube(30, 36)] * 2, "textures": [1, 1]}]  # fmt: skip
    return tn1.evaluate_case(
        ct, SPACING, boxes, readers, {1: cube(10, 20)}, None, tn1.HU_THRESHOLDS
    )


def test_case_metrics_and_summary(tmp_path):
    result = _case()
    assert result["n_nodules"] == 1  # the two-reader finding is not a reference nodule
    (row,) = result["matched"]
    assert row["medsam2_dice"] == 1.0 and row["medsam2_err_mm"] == 0.0
    assert row["box_dice"] < 1.0 and row["box_err_mm"] == pytest.approx(
        abs(12 - tn1.mean_diameter(cube(10, 20), SPACING))
    )
    assert row["texture_median"] == 5 and row["reader_dice"] == 1.0
    assert [d["correct"] for d in result["detections"]] == [True, False]
    for detection in result["detections"]:
        if detection["nodule"] is not None:
            detection["nodule"] = detection["nodule"].model_dump(mode="json")

    threshold = tn1.choose_threshold([result])
    assert threshold in tn1.HU_THRESHOLDS
    summary = tn1.summarise([result], threshold, VerifierThresholds())
    assert summary["n_matched"] == 1 and summary["methods"]["medsam2"]["dice"][0] == 1.0
    assert sum(n for _, n in summary["levels"].values()) == 1  # the empty mask has no level
    meta = {"split": "val", "seed": 0, "threshold": threshold, "score_threshold": 0.5,
            "hu_suspect": 0, "rejected": 1, "rejected_reasons": "duplicate x1",
            "detector": "d 1", "segmenter": "s 1"}  # fmt: skip
    tn1.write_results(tmp_path, "tn1_val", summary, meta)
    text = (tmp_path / "tn1_val.md").read_text(encoding="utf-8")
    assert "MedSAM2" in text and "d 1" in text and "Đồng thuận" in text
    assert "s 1" in (tmp_path / "tn1_val.csv").read_text(encoding="utf-8")


def test_bootstrap_resamples_patients():
    low, high = tn1.bootstrap_ci([[1.0, 1.0], [0.0]])
    assert low == 0.0 and high == 1.0
    assert np.isnan(tn1.bootstrap_ci([[]])[0])


def test_test_split_needs_the_threshold_from_validation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tn1, "REPO_ROOT", tmp_path)
    (tmp_path / "configs/splits").mkdir(parents=True)
    (tmp_path / "configs/splits/lidc_tn1.json").write_text('{"seed": 0, "cases": []}')
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    assert tn1.main(["--split", "test"]) == 2
    assert "val" in capsys.readouterr().err


def test_floating_point_noise_does_not_move_the_outline():
    image = sitk.GetImageFromArray(np.zeros((3, 64, 64), np.int16))
    image.SetSpacing((0.703125, 0.703125, 2.5))
    image.SetOrigin((-166.6, -171.7, -12.3))
    slices = [{"position": np.array([-166.6, -171.7, -12.3 + 2.5 * k]),
               "orientation": np.array([1.0, 0, 0, 0, 1.0, 0]),
               "spacing": np.array([0.703125, 0.703125])} for k in range(3)]  # fmt: skip
    for start in range(3, 40, 7):
        contour = {"z": -9.8, "inclusion": True,
                   "points": _square(start, start + 6, start, start + 6)}  # fmt: skip
        mask = tn1.reader_mask({"contours": [contour]}, slices, image)
        expected = np.zeros((64, 64), bool)
        expected[start + 1 : start + 6, start + 1 : start + 6] = True
        assert (mask[1] == expected).all(), start


def test_rejected_series_are_excluded_but_unprocessed_ones_are_not(tmp_path, monkeypatch):
    monkeypatch.setattr(tn1, "identify_case", lambda folder, salt: f"case-{folder.name}")
    (tmp_path / "errors.jsonl").write_text('{"case": "case-bad", "error": "duplicate z"}\n')
    refused = tn1.preprocessing_errors(tmp_path)
    assert tn1.rejection(tmp_path / "bad", tmp_path, refused, "salt") == "duplicate z"
    assert tn1.rejection(tmp_path / "later", tmp_path, refused, "salt") is None


def test_suspect_or_missing_lobes_stay_out_of_the_confidence_table():
    assert tn1.lobes_usable({"lobes_status": "ok", "lobe_lung_mismatch": False})
    assert not tn1.lobes_usable({"lobes_status": "timeout"})
    assert not tn1.lobes_usable({"lobes_status": "ok", "lobe_lung_mismatch": True})
    result = _case()
    for detection in result["detections"]:
        if detection["nodule"] is not None:
            detection["nodule"] = detection["nodule"].model_dump(mode="json")
    summary = tn1.summarise([result | {"lobes_usable": False}], -400, VerifierThresholds())
    assert sum(n for _, n in summary["levels"].values()) == 0
    assert summary["n_lobes_unusable"] == 1 and summary["n_no_mask"] == 1
    usable = tn1.summarise([result], -400, VerifierThresholds())
    assert usable["levels"]["high"] == (0, 0)  # no screening source, never "high"


def test_score_threshold_maximizes_f1_and_prefers_the_higher_one():
    cases = [{"n_nodules": 2, "boxes": [(0.9, True), (0.62, True), (0.3, False)]}]
    rows = tn1.score_table(cases)
    assert tn1.best_score_threshold(rows) == 0.6  # F1 = 1 from 0.35 to 0.6


def test_verifier_default_is_kept_without_enough_cases():
    def detection(iou, correct):
        return {"nodule": {"mask_box_iou": iou, "mask_outside_box_fraction": 0.0},
                "correct": correct}  # fmt: skip

    few = [{"detections": [detection(0.9, True), detection(0.2, False)]}]
    assert not tn1.choose_verifier(few, VerifierThresholds())["changed"]
    many = [{"detections": [detection(0.8, True)] * 12 + [detection(0.55, False)] * 12}]
    choice = tn1.choose_verifier(many, VerifierThresholds())
    assert choice["changed"] and choice["min_box_iou"] == 0.6
    assert choice["outside_box_fraction"] == 0.3


def test_thresholds_cannot_be_selected_on_the_test_split(capsys):
    assert tn1.main(["--split", "test", "--select-score"]) == 2

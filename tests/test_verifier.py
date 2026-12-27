import numpy as np
import pytest

from lungvfm import schemas
from lungvfm.config import VerifierThresholds
from lungvfm.models import measure
from lungvfm.verify.rules import compare_findings

MODEL = {"name": "m", "version": "1"}


def nodule(**changes):
    values = {
        "id": 1, "box_source": "retinanet3d", "diameter_mm": 8.0, "mean_diameter_mm": 8.0,
        "volume_mm3": 260.0, "mean_hu": 20.0, "lobe": "RUL", "mask_box_iou": 1.0,
        "mask_outside_box_fraction": 0.0,
    }  # fmt: skip
    return schemas.Nodule(**values | changes)


def detection(count):
    box = {"start": (0, 0, 0), "end": (1, 1, 1)}
    boxes = [{"id": i, "box": box} for i in range(1, count + 1)]
    return schemas.NoduleDetectResult(study_id="s", model=MODEL, status="ok", boxes=boxes)


def verify(item, status="ok"):
    segmentation = schemas.NoduleSegmentResult(
        study_id="s", model=MODEL, status=status, nodules=[item]
    )
    return compare_findings(detection(1), segmentation, VerifierThresholds())


HU_OK = {"hu_box_fill": 0.5, "hu_elongation": 1.1, "hu_outside_fraction": 0.0}


def test_high_needs_the_hu_rules_to_have_run():
    findings, flags, warnings = verify(nodule(**HU_OK))
    assert findings[0].confidence == "high" and flags == [] and warnings == []
    findings, flags, _ = verify(nodule())
    assert findings[0].confidence == "medium" and flags == []


@pytest.mark.parametrize(
    "failing",
    [{"hu_box_fill": 0.0, "hu_elongation": None, "hu_outside_fraction": None},
     {"hu_elongation": 6.0}, {"hu_outside_fraction": 0.9}],
)  # fmt: skip
def test_any_hu_rule_gives_one_flag(failing):
    findings, _, _ = verify(nodule(**HU_OK | failing))
    assert (findings[0].confidence, findings[0].flags) == ("medium", ["hu_shape_review"])


def _features(paint):
    ct = np.full((40, 40, 40), -900.0)
    paint(ct)
    box = schemas.Box3D(start=(14, 14, 14), end=(27, 27, 27))
    return measure.hu_shape_features(ct, (1.0, 1.0, 1.0), box)


def test_hu_features_tell_a_ball_from_a_vessel():
    z, y, x = np.indices((40, 40, 40)) - 20
    ball = _features(lambda ct: ct.__setitem__(z**2 + y**2 + x**2 <= 36, 0.0))
    tube = _features(lambda ct: ct.__setitem__(z**2 + y**2 <= 4, 0.0))  # runs along x
    assert ball["hu_box_fill"] > 0.3 and ball["hu_elongation"] < 1.2
    assert ball["hu_outside_fraction"] == 0
    assert tube["hu_elongation"] > 3 and tube["hu_outside_fraction"] > 0.4
    # Thick slices and a box that is not a cube: a swapped axis order would change both numbers
    ct = np.full((20, 40, 60), -900.0)
    ct[8:12, 18:22, 5:55] = 0.0  # a rod along x
    box = schemas.Box3D(start=(20, 15, 7), end=(40, 25, 13))
    rod = measure.hu_shape_features(ct, (0.5, 0.5, 2.5), box)
    assert rod["hu_box_fill"] == round(4 * 4 * 20 / (6 * 10 * 20), 3)
    assert rod["hu_outside_fraction"] == 0.5  # the grown box spans x 10..50
    assert _features(lambda ct: None) == {
        "hu_box_fill": 0.0, "hu_elongation": None, "hu_outside_fraction": None
    }  # fmt: skip


def test_one_and_two_flags():
    findings, _, _ = verify(nodule(mask_box_iou=0.2))
    assert (findings[0].confidence, findings[0].flags) == ("medium", ["mask_box_disagree"])
    findings, _, _ = verify(nodule(mask_box_iou=0.2, lobe="unknown"))
    assert findings[0].confidence == "low"
    assert findings[0].flags == ["mask_box_disagree", "lobe_uncertain"]


def test_stub_inputs_get_no_confidence_level():
    findings, _, _ = verify(nodule(), status="stub")
    assert findings[0].confidence == "not_assessed"


def test_every_detector_box_needs_a_mask():
    segmentation = schemas.NoduleSegmentResult(
        study_id="s", model=MODEL, status="ok", nodules=[nodule(id=1), nodule(id=3)]
    )
    _, flags, warnings = compare_findings(detection(3), segmentation, VerifierThresholds())
    assert [f.finding_id for f in flags if f.code == "box_without_mask"] == [None]
    assert any("[2]" in w for w in warnings)


def test_failed_segmentation_flags_the_boxes():
    segmentation = schemas.NoduleSegmentResult(study_id="s", model=MODEL, status="error")
    _, flags, _ = compare_findings(detection(2), segmentation, VerifierThresholds())
    assert "box_without_mask" in [f.code for f in flags]

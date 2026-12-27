from lungvfm import schemas
from lungvfm.config import VerifierThresholds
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


def test_a_clean_nodule_is_never_high_without_an_independent_source():
    findings, flags, warnings = verify(nodule())
    assert findings[0].confidence == "medium" and flags == [] and warnings == []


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

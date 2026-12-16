import pytest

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


def verify(item, probability=0.9, status="ok"):
    segmentation = schemas.NoduleSegmentResult(
        study_id="s", model=MODEL, status=status, nodules=[item]
    )
    screening = schemas.CtClipZeroShotResult(
        study_id="s", model=MODEL, status=status,
        abnormalities=[{"name": "lung_nodule", "probability": probability}],
    )  # fmt: skip
    return compare_findings(detection(1), segmentation, screening, VerifierThresholds())


def test_agreement_is_high():
    findings, flags, _ = verify(nodule())
    assert findings[0].confidence == "high" and flags == []


def test_one_and_two_flags():
    findings, _, _ = verify(nodule(mask_box_iou=0.2))
    assert (findings[0].confidence, findings[0].flags) == ("medium", ["mask_box_disagree"])
    findings, _, _ = verify(nodule(lobe="unknown"), probability=0.1)
    assert findings[0].confidence == "low"
    assert findings[0].flags == ["screening_conflict", "lobe_uncertain"]


def test_missing_probability_is_flagged_and_never_high():
    findings, flags, warnings = verify(nodule(), probability=None)
    assert findings[0].confidence == "medium" and warnings
    assert [(f.code, f.finding_id) for f in flags] == [("screening_unavailable", None)]


@pytest.mark.parametrize(
    ("diameters", "probability", "conflict"),
    [([], 0.9, True), ([4.0], 0.9, True), ([8.0], 0.9, False), ([], 0.5, False)],
)
def test_screening_positive_without_matching_nodule(diameters, probability, conflict):
    nodules = [nodule(id=i, diameter_mm=d) for i, d in enumerate(diameters, 1)]
    segmentation = schemas.NoduleSegmentResult(
        study_id="s", model=MODEL, status="ok", nodules=nodules
    )
    screening = schemas.CtClipZeroShotResult(
        study_id="s", model=MODEL, status="ok",
        abnormalities=[{"name": "lung_nodule", "probability": probability}],
    )  # fmt: skip
    _, flags, _ = compare_findings(
        detection(len(diameters)), segmentation, screening, VerifierThresholds()
    )
    case_codes = [f.code for f in flags if f.finding_id is None]
    assert case_codes == (["screening_conflict"] if conflict else [])


def test_stub_inputs_get_no_confidence_level():
    findings, _, _ = verify(nodule(), probability=None, status="stub")
    assert findings[0].confidence == "not_assessed"


def test_every_detector_box_needs_a_mask():
    segmentation = schemas.NoduleSegmentResult(
        study_id="s", model=MODEL, status="ok", nodules=[nodule(id=1), nodule(id=3)]
    )
    screening = schemas.CtClipZeroShotResult(study_id="s", model=MODEL, status="ok")
    _, flags, warnings = compare_findings(
        detection(3), segmentation, screening, VerifierThresholds()
    )
    assert [f.finding_id for f in flags if f.code == "box_without_mask"] == [None]
    assert any("[2]" in w for w in warnings)


def test_failed_segmentation_flags_the_boxes():
    segmentation = schemas.NoduleSegmentResult(study_id="s", model=MODEL, status="error")
    screening = schemas.CtClipZeroShotResult(study_id="s", model=MODEL, status="ok")
    _, flags, _ = compare_findings(detection(2), segmentation, screening, VerifierThresholds())
    assert "box_without_mask" in [f.code for f in flags]

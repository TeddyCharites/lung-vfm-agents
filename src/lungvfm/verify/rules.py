"""Rule-based Verifier (design.md 4.2.3, table 4.2): nodule and lobe rules."""

from lungvfm.config import VerifierThresholds
from lungvfm.schemas import (
    Finding,
    Nodule,
    NoduleDetectResult,
    NoduleSegmentResult,
    UncertaintyFlag,
)

FLAG_MESSAGES = {
    "mask_box_disagree": "Mask phân đoạn và hộp phát hiện không khớp, cần xem lại.",
    "lobe_uncertain": "Không xác định được thùy phổi.",
}
CASE_FLAG_MESSAGES = {
    "box_without_mask": (
        "Có hộp phát hiện không có mask phân đoạn: báo cáo có thể thiếu nốt, cần xem lại ảnh."
    ),
    "branch_skipped": "Một nhánh phân tích không được chạy trong lần này.",
}


def nodule_flags(nodule: Nodule, thresholds: VerifierThresholds) -> list[str]:
    flags = []
    if (
        nodule.mask_box_iou < thresholds.min_box_iou
        or nodule.mask_outside_box_fraction > thresholds.outside_box_fraction
    ):
        flags.append("mask_box_disagree")
    if nodule.lobe == "unknown":
        flags.append("lobe_uncertain")
    return flags


def boxes_without_mask(
    detection: NoduleDetectResult, segmentation: NoduleSegmentResult
) -> list[int]:
    """Ids of detector boxes that produced no nodule, whatever the reason."""
    segmented = {n.id for n in segmentation.nodules}
    return [b.id for b in detection.boxes if b.id not in segmented]


def nodule_level(codes: list[str]) -> str:
    """Confidence of one nodule. Never "high": no source independent of the detector checks a
    nodule. CT-CLIP was removed after TN2 (design.md 4.2.3) and the HU/shape rules are not built;
    mask/box agreement is only a consistency check."""
    return "medium" if len(codes) < 2 else "low"


def compare_findings(
    detection: NoduleDetectResult,
    segmentation: NoduleSegmentResult,
    thresholds: VerifierThresholds,
) -> tuple[list[Finding], list[UncertaintyFlag], list[str]]:
    """Merge nodules with their flags. Returns (findings, flags, warnings)."""
    # Agreement between stubs says nothing about reliability, so no level is assigned
    simulated = segmentation.status == "stub"

    findings, flags, warnings = [], [], []
    for nodule in segmentation.nodules:
        finding_id = f"nodule_{nodule.id}"
        codes = nodule_flags(nodule, thresholds)
        findings.append(
            Finding(
                id=finding_id,
                type="nodule",
                values=nodule,
                confidence="not_assessed" if simulated else nodule_level(codes),
                flags=codes,
            )
        )
        flags += [
            UncertaintyFlag(code=c, message=FLAG_MESSAGES[c], finding_id=finding_id) for c in codes
        ]
    unmatched = boxes_without_mask(detection, segmentation)
    if unmatched:
        warnings.append(f"Hộp phát hiện không có mask: {unmatched}")
        code = "box_without_mask"
        flags.append(UncertaintyFlag(code=code, message=CASE_FLAG_MESSAGES[code]))
    return findings, flags, warnings

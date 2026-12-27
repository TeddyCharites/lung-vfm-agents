"""Rule-based Verifier (design.md 4.2.3, table 4.2): nodule and lobe rules."""

from lungvfm.config import VerifierThresholds
from lungvfm.schemas import (
    CtClipZeroShotResult,
    Finding,
    Nodule,
    NoduleDetectResult,
    NoduleSegmentResult,
    UncertaintyFlag,
)

FLAG_MESSAGES = {
    "mask_box_disagree": "Mask phân đoạn và hộp phát hiện không khớp, cần xem lại.",
    "screening_conflict": "Kết quả sàng lọc mâu thuẫn với bộ phát hiện.",
    "lobe_uncertain": "Không xác định được thùy phổi.",
}
CASE_FLAG_MESSAGES = {
    "box_without_mask": (
        "Có hộp phát hiện không có mask phân đoạn: báo cáo có thể thiếu nốt, cần xem lại ảnh."
    ),
    "screening_unavailable": "Không có xác suất sàng lọc để đối chiếu với bộ phát hiện.",
    "branch_skipped": "Một nhánh phân tích không được chạy trong lần này.",
    "screening_conflict": (
        "Sàng lọc gợi ý có nốt nhưng bộ phát hiện không thấy nốt đạt kích thước đối chiếu."
    ),
}


def nodule_flags(
    nodule: Nodule, p_nodule: float | None, thresholds: VerifierThresholds
) -> list[str]:
    flags = []
    if (
        nodule.mask_box_iou < thresholds.min_box_iou
        or nodule.mask_outside_box_fraction > thresholds.outside_box_fraction
    ):
        flags.append("mask_box_disagree")
    if (
        p_nodule is not None
        and nodule.diameter_mm >= thresholds.screening_min_diameter_mm
        and p_nodule < thresholds.clip_low
    ):
        flags.append("screening_conflict")
    if nodule.lobe == "unknown":
        flags.append("lobe_uncertain")
    return flags


def boxes_without_mask(
    detection: NoduleDetectResult, segmentation: NoduleSegmentResult
) -> list[int]:
    """Ids of detector boxes that produced no nodule, whatever the reason."""
    segmented = {n.id for n in segmentation.nodules}
    return [b.id for b in detection.boxes if b.id not in segmented]


def confidence_level(flags: list[str]) -> str:
    return "high" if not flags else ("medium" if len(flags) == 1 else "low")


def nodule_level(codes: list[str], p_nodule: float | None) -> str:
    """Confidence of one nodule: never "high" with a comparison source missing."""
    level = confidence_level(codes)
    return "medium" if p_nodule is None and level == "high" else level


def compare_findings(
    detection: NoduleDetectResult,
    segmentation: NoduleSegmentResult,
    screening: CtClipZeroShotResult,
    thresholds: VerifierThresholds,
) -> tuple[list[Finding], list[UncertaintyFlag], list[str]]:
    """Merge nodules with their flags. Returns (findings, flags, warnings)."""
    p_nodule = next(
        (a.probability for a in screening.abnormalities if a.name == "lung_nodule"), None
    )
    warnings = []
    if p_nodule is None:
        warnings.append("Không có xác suất sàng lọc: đã bỏ qua quy tắc đối chiếu với sàng lọc.")
    # Agreement between stubs says nothing about reliability, so no level is assigned
    simulated = "stub" in (segmentation.status, screening.status)

    findings, flags = [], []
    for nodule in segmentation.nodules:
        finding_id = f"nodule_{nodule.id}"
        codes = nodule_flags(nodule, p_nodule, thresholds)
        level = nodule_level(codes, p_nodule)
        findings.append(
            Finding(
                id=finding_id,
                type="nodule",
                values=nodule,
                confidence="not_assessed" if simulated else level,
                flags=codes,
            )
        )
        flags += [
            UncertaintyFlag(code=c, message=FLAG_MESSAGES[c], finding_id=finding_id) for c in codes
        ]
    case_codes = []
    unmatched = boxes_without_mask(detection, segmentation)
    if unmatched:
        case_codes.append("box_without_mask")
        warnings.append(f"Hộp phát hiện không có mask: {unmatched}")
    if p_nodule is None:
        case_codes.append("screening_unavailable")
    elif (
        segmentation.has_result
        and p_nodule >= thresholds.clip_high
        and not any(
            n.diameter_mm >= thresholds.screening_min_diameter_mm for n in segmentation.nodules
        )
    ):
        case_codes.append("screening_conflict")
    flags += [UncertaintyFlag(code=c, message=CASE_FLAG_MESSAGES[c]) for c in case_codes]
    return findings, flags, warnings

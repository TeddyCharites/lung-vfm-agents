"""Stub tools for the demo: results come from the known truth of a synthetic case.

No scores or probabilities are invented. For any other image every tool reports
"model_unavailable". Replace these functions with real model wrappers, keeping signatures.
"""

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from lungvfm.io.nifti import array_to_image, read_image, write_image
from lungvfm.models import measure
from lungvfm.schemas import (
    Abnormality,
    CtClipZeroShotResult,
    FibrosisSegmentResult,
    LobeSegmentResult,
    ModelInfo,
    Nodule,
    NoduleBox,
    NoduleDetectResult,
    NoduleSegmentResult,
)
from lungvfm.synthetic import LOBE_NAMES, TRUTH_FILE, find_truth
from lungvfm.tool_io import NoduleSegmentInput, ToolInput

STUB_VERSION = "0.0.0-stub"
NOT_SYNTHETIC = "No model weights: stubs only support synthetic demo cases."
NO_FIBROSIS_TRUTH = "Synthetic case has fibrosis but no truth mask: the stub cannot report it."


def model_info(name: str) -> ModelInfo:
    return ModelInfo(name=f"{name}-stub", version=STUB_VERSION)


def _common(inp: ToolInput, name: str, status: str) -> dict:
    warnings = [NOT_SYNTHETIC] if status == "model_unavailable" else []
    return {
        "study_id": inp.study_id,
        "model": model_info(name),
        "status": status,
        "warnings": warnings,
    }


def _truth_dir(inp: ToolInput) -> Path | None:
    return find_truth(read_image(inp.image_path), inp.truth_root)


def _array(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(read_image(path))


def screen_ct_clip(inp: ToolInput) -> CtClipZeroShotResult:
    truth_dir = _truth_dir(inp)
    if truth_dir is None:
        return CtClipZeroShotResult(**_common(inp, "ct-clip", "model_unavailable"))
    truth = json.loads((truth_dir / TRUTH_FILE).read_text(encoding="utf-8"))
    return CtClipZeroShotResult(
        **_common(inp, "ct-clip", "stub"),
        abnormalities=[
            Abnormality(name="lung_nodule", present=bool(truth["nodules"])),
            Abnormality(name="pulmonary_fibrosis", present=truth["has_fibrosis"]),
        ],
    )


def detect_nodules(inp: ToolInput) -> NoduleDetectResult:
    truth_dir = _truth_dir(inp)
    if truth_dir is None:
        return NoduleDetectResult(**_common(inp, "retinanet3d", "model_unavailable"))
    labels = _array(truth_dir / "nodules.nii.gz")
    boxes = [
        NoduleBox(id=int(i), box=measure.mask_to_box(labels == i))
        for i in np.unique(labels)
        if i > 0
    ]
    return NoduleDetectResult(**_common(inp, "retinanet3d", "stub"), boxes=boxes)


def segment_lobes_vfm(inp: ToolInput) -> LobeSegmentResult:
    truth_dir = _truth_dir(inp)
    if truth_dir is None:
        return LobeSegmentResult(**_common(inp, "vista3d", "model_unavailable"))
    image = read_image(truth_dir / "lobes.nii.gz")
    labels = sitk.GetArrayFromImage(image)
    path = inp.output_dir / "lobes_mask.nii.gz"
    write_image(image, path)
    return LobeSegmentResult(
        **_common(inp, "vista3d", "stub"),
        lobes=[name for label, name in LOBE_NAMES.items() if (labels == label).any()],
        mask_path=str(path),
    )


def segment_nodule_medsam2(inp: NoduleSegmentInput) -> NoduleSegmentResult:
    truth_dir = _truth_dir(inp)
    if truth_dir is None:
        return NoduleSegmentResult(**_common(inp, "medsam2", "model_unavailable"))
    image = read_image(inp.image_path)
    ct = sitk.GetArrayFromImage(image)
    spacing = image.GetSpacing()
    truth = _array(truth_dir / "nodules.nii.gz")
    lobe_labels = _array(inp.lobe_mask_path) if inp.lobe_mask_path else None

    combined = np.zeros(truth.shape, dtype=np.uint8)
    nodules = []
    for box in inp.boxes:
        mask = truth == box.id
        if not mask.any():
            continue
        combined[mask] = box.id
        long_axis, short_axis = measure.axial_diameters(mask, spacing)
        from_box = measure.box_diameter(box.box, spacing)
        nodules.append(
            Nodule(
                id=box.id,
                box_source=inp.box_source,
                diameter_mm=round(long_axis, 1),
                mean_diameter_mm=round((long_axis + short_axis) / 2, 1),
                volume_mm3=round(float(mask.sum() * np.prod(spacing)), 1),
                mean_hu=round(float(ct[mask].mean()), 1),
                lobe=measure.majority_lobe(mask, lobe_labels, LOBE_NAMES),
                detector_score=box.detector_score,
                mask_box_diameter_gap=round(abs(long_axis - from_box) / from_box, 3),
                mask_outside_box_fraction=round(measure.outside_box_fraction(mask, box.box), 3),
            )
        )
    path = inp.output_dir / "nodule_mask.nii.gz"
    write_image(array_to_image(combined, image), path)
    return NoduleSegmentResult(
        **_common(inp, "medsam2", "stub"), nodules=nodules, mask_path=str(path)
    )


def segment_fibrosis_vfm(inp: ToolInput) -> FibrosisSegmentResult:
    truth_dir = _truth_dir(inp)
    if truth_dir is None:
        return FibrosisSegmentResult(**_common(inp, "fibrosis-vfm", "model_unavailable"))
    truth = json.loads((truth_dir / TRUTH_FILE).read_text(encoding="utf-8"))
    if truth["has_fibrosis"]:
        # The truth holds no fibrosis mask, so there is nothing to report
        unavailable = _common(inp, "fibrosis-vfm", "model_unavailable")
        return FibrosisSegmentResult(**unavailable | {"warnings": [NO_FIBROSIS_TRUTH]})
    image = read_image(inp.image_path)
    path = inp.output_dir / "fibrosis_mask.nii.gz"
    empty = np.zeros(image.GetSize()[::-1], dtype=np.uint8)
    write_image(array_to_image(empty, image), path)
    return FibrosisSegmentResult(
        **_common(inp, "fibrosis-vfm", "stub"), fibrosis_percent=0.0, mask_path=str(path)
    )

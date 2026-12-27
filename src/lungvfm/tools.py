"""Tool registry. Step W4-1 exposes these functions through an MCP server."""

import logging
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import SimpleITK as sitk
import torch
from pydantic import BaseModel

from lungvfm import schemas
from lungvfm.io.nifti import array_to_image, read_image, write_image
from lungvfm.models import ct_clip, measure, medsam2, retinanet, stubs
from lungvfm.preprocess.lungs import LOBE_LABELS
from lungvfm.rag.search import search_guidelines
from lungvfm.tool_io import NoduleSegmentInput, ToolInput

logger = logging.getLogger(__name__)
RAG_MODEL = schemas.ModelInfo(name="hybrid-rag", version="unavailable")


def detect_nodules(inp: ToolInput) -> schemas.NoduleDetectResult:
    """RetinaNet 3D (MONAI bundle). Without weights: model_unavailable, no boxes."""
    try:
        if inp.models_dir is None:
            raise FileNotFoundError
        model = retinanet.RetinaNetModel(inp.models_dir, inp.device)
    except FileNotFoundError:
        return schemas.NoduleDetectResult(
            study_id=inp.study_id,
            model=retinanet.model_info(),
            status="model_unavailable",
            warnings=["RetinaNet weights not found: run scripts/download_retinanet.py."],
        )
    image = read_image(inp.image_path)
    try:
        found = model.detect(image)
    finally:
        del model
        if inp.device.startswith("cuda"):
            torch.cuda.empty_cache()
    warnings = []
    if found.patch_size != retinanet.CONFIG_PATCH:
        warnings.append(f"Out of GPU memory: patch reduced to {found.patch_size}.")
    return schemas.NoduleDetectResult(
        study_id=inp.study_id,
        model=retinanet.model_info(retinanet.file_sha256(retinanet.weights_path(inp.models_dir))),
        status="ok",
        boxes=retinanet.nodule_boxes(image, found.boxes, inp.detector_score_threshold),
        patch_size=found.patch_size,
        runtime_s=found.runtime_s,
        peak_vram_mb=found.peak_vram_mb,
        warnings=warnings,
    )


def segment_nodule_medsam2(inp: NoduleSegmentInput) -> schemas.NoduleSegmentResult:
    """MedSAM2 masks and measurements for the detector boxes. A box whose mask is empty produces
    no nodule (the Verifier flags it). Without code or weights: model_unavailable."""

    def result(status: str, info: schemas.ModelInfo, **fields) -> schemas.NoduleSegmentResult:
        return schemas.NoduleSegmentResult(
            study_id=inp.study_id, model=info, status=status, **fields
        )

    unavailable = ["MedSAM2 not found: run scripts/download_medsam2.py."]
    if inp.models_dir is None:
        return result("model_unavailable", medsam2.model_info(), warnings=unavailable)
    if not inp.boxes:  # nothing to prompt: do not load the model
        try:
            medsam2.check_installed(inp.models_dir)
        except FileNotFoundError:
            return result("model_unavailable", medsam2.model_info(), warnings=unavailable)
        info = medsam2.model_info(medsam2.file_sha256(medsam2.weights_path(inp.models_dir)))
        return result("ok", info, warnings=["No boxes: nothing to segment."])
    try:
        model = medsam2.MedSam2Model(inp.models_dir, inp.device)
    except FileNotFoundError:
        return result("model_unavailable", medsam2.model_info(), warnings=unavailable)
    image = read_image(inp.image_path)
    ct = sitk.GetArrayFromImage(image)
    try:
        found = model.segment(ct, {b.id: b.box for b in inp.boxes})
    finally:
        info = model.info
        del model
        if inp.device.startswith("cuda"):
            torch.cuda.empty_cache()
    lobes = None
    if inp.lobe_mask_path:
        lobes = sitk.GetArrayFromImage(read_image(inp.lobe_mask_path))
    combined = np.zeros(ct.shape, dtype=np.uint16)
    nodules = []
    for box in inp.boxes:  # boxes come best score first: an overlap stays with the better box
        mask = found.masks.get(box.id)
        if mask is None:
            continue
        combined[mask & (combined == 0)] = box.id
        nodules.append(
            schemas.Nodule(
                id=box.id,
                box_source=inp.box_source,
                lobe=measure.majority_lobe(mask, lobes, LOBE_LABELS),
                detector_score=box.detector_score,
                **measure.nodule_measurements(mask, ct, image.GetSpacing(), box.box),
            )
        )
    path = inp.output_dir / "nodule_mask.nii.gz"
    write_image(array_to_image(combined, image), path)
    return result("ok", info, nodules=nodules, mask_path=str(path), peak_vram_mb=found.peak_vram_mb)


def screen_ct_clip(inp: ToolInput) -> schemas.CtClipZeroShotResult:
    """Whole-scan zero-shot probabilities. `present` stays None: no threshold has been chosen.
    Without code or weights: model_unavailable."""

    def result(status: str, info: schemas.ModelInfo, **fields) -> schemas.CtClipZeroShotResult:
        return schemas.CtClipZeroShotResult(
            study_id=inp.study_id, model=info, status=status, **fields
        )

    unavailable = ["CT-CLIP not found: run scripts/download_ct_clip.py."]
    if inp.models_dir is None:
        return result("model_unavailable", ct_clip.model_info(), warnings=unavailable)
    try:
        encoder = ct_clip.CtClipEncoder(inp.models_dir, inp.device)
    except FileNotFoundError:
        return result("model_unavailable", ct_clip.model_info(), warnings=unavailable)
    info = encoder.info
    try:
        found, _ = ct_clip.screen(encoder, inp.image_path, ct_clip.load_prompts())
    finally:
        del encoder
        if inp.device.startswith("cuda"):
            torch.cuda.empty_cache()
    abnormalities = [
        schemas.Abnormality(name=name, probability=probability)
        for name, probability in found.probabilities.items()
    ]
    return result(
        "ok",
        info,
        abnormalities=abnormalities,
        peak_vram_mb=found.peak_vram_mb,
        warnings=[
            "Voxel orientation not yet checked against the CT-RATE training data.",
            "Screening thresholds (clip_low, clip_high) are not calibrated for this model.",
        ],
    )


class Tool(NamedTuple):
    function: Callable
    result_type: type[schemas.ToolResult]
    model: schemas.ModelInfo  # reported when the tool crashes or cannot run
    synthetic: "Tool | None" = None  # used instead when the case is flagged synthetic


def _stub(function: Callable, result_type, model_name: str) -> Tool:
    return Tool(function, result_type, stubs.model_info(model_name))


TOOL_REGISTRY: dict[str, Tool] = {
    "screen_ct_clip": Tool(
        screen_ct_clip,
        schemas.CtClipZeroShotResult,
        ct_clip.model_info(),
        synthetic=_stub(stubs.screen_ct_clip, schemas.CtClipZeroShotResult, "ct-clip"),
    ),
    "detect_nodules": Tool(
        detect_nodules,
        schemas.NoduleDetectResult,
        retinanet.model_info(),
        synthetic=_stub(stubs.detect_nodules, schemas.NoduleDetectResult, "retinanet3d"),
    ),
    "segment_nodule_medsam2": Tool(
        segment_nodule_medsam2,
        schemas.NoduleSegmentResult,
        medsam2.model_info(),
        synthetic=_stub(stubs.segment_nodule_medsam2, schemas.NoduleSegmentResult, "medsam2"),
    ),
    "segment_lobes_vfm": _stub(stubs.segment_lobes_vfm, schemas.LobeSegmentResult, "vista3d"),
    "segment_fibrosis_vfm": _stub(
        stubs.segment_fibrosis_vfm, schemas.FibrosisSegmentResult, "fibrosis-vfm"
    ),
    "search_guidelines": Tool(search_guidelines, schemas.GuidelineResult, RAG_MODEL),
}


def run_tool(name: str, inp: BaseModel) -> schemas.ToolResult:
    """Call a tool; a crash becomes status="error" with no results."""
    tool = TOOL_REGISTRY[name]
    if tool.synthetic and getattr(inp, "synthetic", False):
        tool = tool.synthetic
    try:
        return tool.function(inp)
    except Exception as error:  # one failing model must not stop the case
        # Only the exception type: messages may contain file names with patient data
        logger.warning("Tool %s failed: %s", name, type(error).__name__)
        return tool.result_type(
            study_id=inp.study_id,
            model=tool.model,
            status="error",
            warnings=[f"{name} failed: {type(error).__name__}"],
        )

"""Tool registry. Step W4-1 exposes these functions through an MCP server."""

import logging
from collections.abc import Callable
from typing import NamedTuple

import torch
from pydantic import BaseModel

from lungvfm import schemas
from lungvfm.io.nifti import read_image
from lungvfm.models import retinanet, stubs
from lungvfm.tool_io import GuidelineQuery, ToolInput

logger = logging.getLogger(__name__)
RAG_MODEL = schemas.ModelInfo(name="hybrid-rag", version="none")


def search_guidelines(inp: GuidelineQuery) -> schemas.GuidelineResult:
    """RAG is built in step W1-5; until then report it as unavailable."""
    return schemas.GuidelineResult(
        study_id=inp.study_id,
        model=RAG_MODEL,
        status="model_unavailable",
        warnings=["Guideline index is not built yet."],
    )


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


class Tool(NamedTuple):
    function: Callable
    result_type: type[schemas.ToolResult]
    model: schemas.ModelInfo  # reported when the tool crashes or cannot run
    synthetic: "Tool | None" = None  # used instead when the case is flagged synthetic


def _stub(function: Callable, result_type, model_name: str) -> Tool:
    return Tool(function, result_type, stubs.model_info(model_name))


TOOL_REGISTRY: dict[str, Tool] = {
    "screen_ct_clip": _stub(stubs.screen_ct_clip, schemas.CtClipZeroShotResult, "ct-clip"),
    "detect_nodules": Tool(
        detect_nodules,
        schemas.NoduleDetectResult,
        retinanet.model_info(),
        synthetic=_stub(stubs.detect_nodules, schemas.NoduleDetectResult, "retinanet3d"),
    ),
    "segment_nodule_medsam2": _stub(
        stubs.segment_nodule_medsam2, schemas.NoduleSegmentResult, "medsam2"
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

"""Tool registry. Step W4-1 exposes these functions through an MCP server."""

import logging
from collections.abc import Callable
from typing import NamedTuple

from pydantic import BaseModel

from lungvfm import schemas
from lungvfm.models import stubs
from lungvfm.tool_io import GuidelineQuery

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


class Tool(NamedTuple):
    function: Callable
    result_type: type[schemas.ToolResult]
    model: schemas.ModelInfo  # reported when the tool crashes or cannot run


def _stub(function: Callable, result_type, model_name: str) -> Tool:
    return Tool(function, result_type, stubs.model_info(model_name))


TOOL_REGISTRY: dict[str, Tool] = {
    "screen_ct_clip": _stub(stubs.screen_ct_clip, schemas.CtClipZeroShotResult, "ct-clip"),
    "detect_nodules": _stub(stubs.detect_nodules, schemas.NoduleDetectResult, "retinanet3d"),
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

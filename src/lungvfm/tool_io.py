"""Tool input schemas."""

from pathlib import Path

from pydantic import BaseModel, Field

from lungvfm.schemas import NoduleBox


class ToolInput(BaseModel):
    study_id: str
    image_path: Path
    output_dir: Path
    truth_root: Path  # only used by stubs


class NoduleSegmentInput(ToolInput):
    boxes: list[NoduleBox] = Field(default_factory=list)
    box_source: str = "retinanet3d"
    lobe_mask_path: Path | None = None


class GuidelineQuery(BaseModel):
    study_id: str
    query: str

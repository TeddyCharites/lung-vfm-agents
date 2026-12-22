"""Tool input schemas."""

from pathlib import Path

from pydantic import BaseModel, Field

from lungvfm.schemas import NoduleBox


class ToolInput(BaseModel):
    study_id: str
    image_path: Path
    output_dir: Path
    truth_root: Path  # only used by stubs
    synthetic: bool = False  # explicit flag of a synthetic demo case: run stubs, not models
    models_dir: Path | None = None  # downloaded weights; None means no weights
    device: str = "cpu"
    detector_score_threshold: float = 0.5  # boxes below it are not reported


class NoduleSegmentInput(ToolInput):
    boxes: list[NoduleBox] = Field(default_factory=list)
    box_source: str = "retinanet3d"
    lobe_mask_path: Path | None = None


class GuidelineQuery(BaseModel):
    study_id: str
    query: str
    rag_dir: Path | None = None  # built index; None means not built
    models_dir: Path | None = None  # folder with the bge models
    top_k: int = 4
    rerank: bool = True
    candidates: int = 20
    device: str = "cpu"

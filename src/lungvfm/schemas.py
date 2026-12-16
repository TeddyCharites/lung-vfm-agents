"""Pydantic schemas for tool outputs, findings, reports and review decisions."""

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

ToolStatus = Literal["ok", "stub", "model_unavailable", "error"]
Lobe = Literal["LUL", "LLL", "RUL", "RML", "RLL", "unknown"]
Confidence = Literal["high", "medium", "low", "not_assessed"]


class ModelInfo(BaseModel):
    name: str
    version: str


class ToolResult(BaseModel):
    """Common part of every tool output (design.md 4.4.4)."""

    # Fields that must stay empty when the tool did not produce a result
    result_fields: ClassVar[tuple[str, ...]] = ()

    study_id: str
    model: ModelInfo
    status: ToolStatus
    warnings: list[str] = Field(default_factory=list)
    peak_vram_mb: float | None = None

    @model_validator(mode="after")
    def _no_results_without_model(self):
        if self.status in ("model_unavailable", "error"):
            filled = [f for f in self.result_fields if getattr(self, f) not in (None, [])]
            if filled:
                raise ValueError(f"status={self.status} must not carry results: {filled}")
        return self

    @property
    def has_result(self) -> bool:
        return self.status in ("ok", "stub")


class Box3D(BaseModel):
    """Voxel indices in (x, y, z) order; the end index is exclusive."""

    start: tuple[int, int, int]
    end: tuple[int, int, int]


class NoduleBox(BaseModel):
    id: int
    box: Box3D
    detector_score: float | None = None


class NoduleDetectResult(ToolResult):
    result_fields = ("boxes",)
    boxes: list[NoduleBox] = Field(default_factory=list)


class Nodule(BaseModel):
    id: int
    box_source: str
    diameter_mm: float  # longest in-plane axis
    mean_diameter_mm: float  # mean of long and short axes
    volume_mm3: float
    mean_hu: float
    lobe: Lobe
    detector_score: float | None = None
    mask_box_iou: float  # 3D IoU of the mask's bounding box and the detector box
    mask_outside_box_fraction: float


class NoduleSegmentResult(ToolResult):
    result_fields = ("nodules", "mask_path")
    nodules: list[Nodule] = Field(default_factory=list)
    mask_path: str | None = None


class FibrosisSegmentResult(ToolResult):
    result_fields = ("fibrosis_percent", "mask_path")
    fibrosis_percent: float | None = None
    mask_path: str | None = None


class Abnormality(BaseModel):
    name: str
    present: bool | None = None
    probability: float | None = None


class CtClipZeroShotResult(ToolResult):
    result_fields = ("abnormalities",)
    abnormalities: list[Abnormality] = Field(default_factory=list)


class LobeSegmentResult(ToolResult):
    result_fields = ("lobes", "mask_path")
    lobes: list[Lobe] = Field(default_factory=list)
    mask_path: str | None = None


class GuidelineHit(BaseModel):
    document: str
    section: str
    page: int
    text: str


class GuidelineResult(ToolResult):
    result_fields = ("hits",)
    hits: list[GuidelineHit] = Field(default_factory=list)


class UncertaintyFlag(BaseModel):
    code: str
    message: str  # Vietnamese, shown to the doctor; must not contain numbers
    finding_id: str | None = None


class Finding(BaseModel):
    id: str  # e.g. "nodule_1"
    type: Literal["nodule"]
    values: Nodule
    confidence: Confidence
    flags: list[str] = Field(default_factory=list)


class DraftReport(BaseModel):
    template: str  # LLM output with {placeholders}
    text: str  # rendered by code from tool JSON
    llm: ModelInfo
    simulated: bool


class ReviewDecision(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1)
    edited_text: str | None = None

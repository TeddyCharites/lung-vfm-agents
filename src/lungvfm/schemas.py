"""Pydantic schemas for tool outputs, findings, reports and review decisions."""

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

ToolStatus = Literal["ok", "stub", "model_unavailable", "error"]
Lobe = Literal["LUL", "LLL", "RUL", "RML", "RLL", "unknown"]
Confidence = Literal["high", "medium", "low", "not_assessed"]
NoduleType = Literal["solid", "part_solid", "ground_glass", "not_assessed"]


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
    runtime_s: float | None = None  # wall time of the call, filled by run_tool if not set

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


SourceFormat = Literal["dicom", "mhd", "nifti"]
StepStatus = Literal["ok", "model_unavailable", "error"]
KnownLobe = Literal["LUL", "LLL", "RUL", "RML", "RLL"]


class PreprocessResult(BaseModel):
    """Output of preprocessing one case (design.md 4.4.1).

    The stored image keeps the original spacing (LPS, raw HU, nothing clipped); each model resamples
    it itself, so small nodules are interpolated only once. Lung/lobe masks come from lungmask; if
    it fails the image is still valid and the masks are empty with lobes "unknown", never guessed.
    """

    case_id: str  # salted hash, never derived from patient data in clear
    status: Literal["ok", "error"]
    source_format: SourceFormat | None = None
    # True only when anonymize_dicom actually ran; "not_applicable" for NIfTI/MHD input
    anonymized: bool | Literal["not_applicable"] = False
    series_note: str | None = None  # which DICOM series was chosen and why
    spacing_mm: tuple[float, float, float] | None = None  # (x, y, z), original
    size_voxels: tuple[int, int, int] | None = None  # (x, y, z)
    pixel_padding_replaced: bool = False  # outside-FOV voxels set to -1024 HU
    clamped_voxels: int = Field(default=0, ge=0)  # voxels below -1024 HU raised to -1024
    clamped_fov_fraction: float | None = None  # clamped share inside the inscribed ellipse
    lung_median_hu: float | None = None  # median HU inside the lung mask (None if not measurable)
    hu_suspect: bool = False  # HU scale looks wrong: do not trust intensities of this case
    dropped_outlier_slice: bool = False  # one stray first/last slice was left out
    slice_irregular: bool = False  # uneven slice gaps were re-gridded to an even z step
    image_path: str | None = None
    lung_status: StepStatus = "model_unavailable"
    lung_model: ModelInfo | None = None
    lung_mask_path: str | None = None
    lobe_mask_path: str | None = None
    lobes_status: Literal["ok", "unknown", "timeout"] = "unknown"  # timeout: lobe step killed
    lung_volume_ml: float | None = None
    lobe_volumes_ml: dict[KnownLobe, float] = Field(default_factory=dict)
    lobe_fill: Literal["nearest"] | None = None  # unlabelled lung voxels filled with nearest lobe
    lobe_filled_percent: float | None = None  # voxels filled after cleaning, % of lung mask
    lobes_outside_lung_fraction: float | None = (
        None  # share of RAW lobe labels outside the R231 mask (before clipping)
    )
    lobe_lung_mismatch: bool = False  # lobe mask is suspect: drop from lobe-dependent analyses only
    device: str | None = None  # device lungmask really used (CPU after a CUDA fallback)
    runtime_s: float | None = None
    peak_vram_mb: float | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def _consistent(self):
        if self.status == "error":
            if self.image_path or self.lung_mask_path or self.lobe_mask_path:
                raise ValueError("status=error must not carry output paths")
        elif self.image_path is None:
            raise ValueError("status=ok needs image_path")
        if self.lung_status != "ok":
            if (self.lung_mask_path or self.lobe_mask_path or self.lung_volume_ml is not None
                    or self.lobe_volumes_ml or self.lobes_status == "ok"):  # fmt: skip
                raise ValueError(f"lung_status={self.lung_status} must not carry lung results")
        elif self.lung_model is None:
            raise ValueError("lung_status=ok needs lung_model (name and version)")
        if self.lobes_status != "ok" and (
            self.lobe_mask_path or self.lobe_volumes_ml or self.lobe_fill
        ):
            raise ValueError(f"lobes_status={self.lobes_status} must not carry lobe results")
        return self


class Box3D(BaseModel):
    """Voxel indices in (x, y, z) order; the end index is exclusive."""

    start: tuple[int, int, int]
    end: tuple[int, int, int]


class NoduleBox(BaseModel):
    id: int
    box: Box3D
    detector_score: float | None = None
    center_mm: tuple[float, float, float] | None = None  # world (LPS), as in ITK/.mhd
    size_mm: tuple[float, float, float] | None = None


class NoduleDetectResult(ToolResult):
    result_fields = ("boxes",)
    boxes: list[NoduleBox] = Field(default_factory=list)
    patch_size: tuple[int, int, int] | None = None  # sliding window really used (model voxels)


class Nodule(BaseModel):
    id: int
    box_source: str
    diameter_mm: float  # longest in-plane axis
    mean_diameter_mm: float  # mean of long and short axes
    volume_mm3: float
    mean_hu: float
    lobe: Lobe
    nodule_type: NoduleType = "not_assessed"  # no model classifies it yet: never guessed
    detector_score: float | None = None
    mask_box_iou: float  # 3D IoU of the mask's bounding box and the detector box
    mask_outside_box_fraction: float
    # Dense tissue at the box, from the CT alone; None when the HU rules were not computed
    hu_box_fill: float | None = None
    hu_elongation: float | None = None  # None also when there is no dense tissue
    hu_outside_fraction: float | None = None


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
    version: str
    section: str  # heading path of the passage
    page: int  # PDF page counted from 1 (what a viewer shows); the citation uses it
    page_end: int
    printed_page: str | None = None  # as printed on the page; informational, never scored
    text: str
    citation: str  # "[document, mục section, trang N]", built by code from the fields above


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


class CompareResult(ToolResult):
    """compare_findings: rule code, not a model; `model` names the rule set."""

    result_fields = ("findings", "uncertainty_flags")
    findings: list[Finding] = Field(default_factory=list)
    uncertainty_flags: list[UncertaintyFlag] = Field(default_factory=list)


class DraftReport(BaseModel):
    template: str  # LLM output with {placeholders}
    text: str  # rendered by code from tool JSON
    llm: ModelInfo
    simulated: bool


class RunConfig(BaseModel):
    """What a run uses (design.md 5.4). models: "vfm" = foundation models, "baseline" =
    specialist models only, "both". agents: "single" = one LLM agent with all tools."""

    models: Literal["vfm", "baseline", "both"] = "vfm"
    agents: Literal["single", "multi", "multi_no_verifier", "multi_no_critic"] = "multi"


class ReviewDecision(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1)
    edited_text: str | None = None

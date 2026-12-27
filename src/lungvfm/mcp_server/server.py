"""The nine tools of design.md table 4.3 as MCP tools.

A caller names a case (study id), boxes or a search query. Paths, device, weights and thresholds
come from the server's own settings, so an LLM cannot point a tool at another file or change how a
model runs. Images live in STORAGE_DIR/cases/<study_id>/.
"""

import json
import re
import shutil
from pathlib import Path

from mcp.server import MCPServer

from lungvfm.config import Settings, load_settings
from lungvfm.preprocess.run import process_case
from lungvfm.safelog import describe_error, setup_safe_logging
from lungvfm.schemas import (
    CompareResult,
    CtClipZeroShotResult,
    ModelInfo,
    NoduleBox,
    NoduleDetectResult,
    NoduleSegmentResult,
)
from lungvfm.synthetic import is_synthetic_file
from lungvfm.tool_io import GuidelineQuery, NoduleSegmentInput, ToolInput
from lungvfm.tools import run_tool
from lungvfm.verify.rules import compare_findings as apply_rules

STUDY_ID = re.compile(r"CT-[0-9a-f]{8}")
RULES_MODEL = ModelInfo(name="verifier-rules", version="1")
TOOL_NAMES = (
    "preprocess_ct",
    "screen_ct_clip",
    "detect_nodules",
    "segment_nodule_medsam2",
    "segment_lobes",
    "segment_fibrosis_vfm",
    "segment_fibrosis_nnunet",
    "compare_findings",
    "search_guidelines",
)


def case_dir(settings: Settings, study_id: str) -> Path:
    if not STUDY_ID.fullmatch(study_id):
        raise ValueError("study_id must look like CT-1a2b3c4d")
    return settings.storage_dir / "cases" / study_id


def synthetic_flag(folder: Path) -> bool:
    """What was recorded when the case was registered (the stored copy of the image may have lost
    its header note); never taken from the caller."""
    meta = folder / "case.json"
    if meta.is_file():
        return bool(json.loads(meta.read_text(encoding="utf-8"))["synthetic"])
    return is_synthetic_file(folder / "ct.nii.gz")


def tool_input(settings: Settings, study_id: str) -> dict:
    folder = case_dir(settings, study_id)
    image = folder / "ct.nii.gz"
    if not image.is_file():
        raise ValueError(f"No image is registered for {study_id}")
    return {
        "study_id": study_id,
        "image_path": image,
        "output_dir": folder,
        "truth_root": settings.storage_dir / "demo",
        "synthetic": synthetic_flag(folder),
        "models_dir": settings.data_dir / "models",
        "device": settings.device,
        "detector_score_threshold": settings.detector.score_threshold,
    }


def build_server(settings: Settings) -> MCPServer:
    server = MCPServer("lung-vfm-tools", log_level="WARNING")

    def vision(name: str, study_id: str) -> dict:
        inp = ToolInput(**tool_input(settings, study_id))
        return run_tool(name, inp).model_dump(mode="json")

    @server.tool()
    def preprocess_ct(study_id: str) -> dict:
        """Anonymise and preprocess the raw upload of a case (DICOM folder, .mhd or NIfTI in
        cases/<study_id>/upload): HU volume in LPS at the original spacing, lung and lobe masks
        (lungmask), lung volume in mL, spacing in mm. Run once before any other tool on raw data."""
        folder = case_dir(settings, study_id)
        upload = folder / "upload"
        sources = sorted(upload.iterdir()) if upload.is_dir() else []
        if not sources:
            raise ValueError(f"No upload found for {study_id}")
        headers = [p for p in sources if p.suffix.lower() in (".mhd", ".mha")]
        source = headers[0] if headers else sources[0] if len(sources) == 1 else upload
        output = folder / "preprocessed"
        output.mkdir(parents=True, exist_ok=True)
        try:
            result = process_case(source, output, settings)
        except Exception as error:  # noqa: BLE001  library messages may quote paths or tags
            raise ValueError(f"preprocessing failed: {describe_error(error)}") from None
        if result.status == "ok":  # the other tools read these files
            shutil.copy(result.image_path, folder / "ct.nii.gz")
            if result.lobe_mask_path:
                shutil.copy(result.lobe_mask_path, folder / "lobe_mask.nii.gz")
            meta = {"synthetic": False, "spacing_mm": list(result.spacing_mm)}
            (folder / "case.json").write_text(json.dumps(meta), encoding="utf-8")
        return result.model_dump(mode="json")

    @server.tool()
    def screen_ct_clip(study_id: str) -> dict:
        """Whole-scan zero-shot screening with CT-CLIP: probability (0 to 1, not calibrated) of
        lung nodule and of pulmonary fibrosis. No location. Use first, to cross-check the other
        models."""
        return vision("screen_ct_clip", study_id)

    @server.tool()
    def detect_nodules(study_id: str) -> dict:
        """RetinaNet 3D nodule detection: boxes in voxel indices (x, y, z) with a detector score
        and size in mm. Use before segment_nodule_medsam2, which needs these boxes."""
        return vision("detect_nodules", study_id)

    @server.tool()
    def segment_nodule_medsam2(study_id: str, boxes: list[NoduleBox]) -> dict:
        """MedSAM2 3D mask of each detector box, with longest and mean diameter in mm, volume in
        mm3, mean HU, lobe and agreement with the box. `boxes` are the ones detect_nodules
        returned, unchanged."""
        base = tool_input(settings, study_id)
        lobe_mask = base["output_dir"] / "lobe_mask.nii.gz"
        inp = NoduleSegmentInput(
            **base, boxes=boxes, lobe_mask_path=lobe_mask if lobe_mask.is_file() else None
        )
        return run_tool("segment_nodule_medsam2", inp).model_dump(mode="json")

    @server.tool()
    def segment_lobes(study_id: str) -> dict:
        """Five-lobe mask (lungmask, not a foundation model). Use to name the lobe of a nodule."""
        return vision("segment_lobes", study_id)

    @server.tool()
    def segment_fibrosis_vfm(study_id: str) -> dict:
        """Fibrosis mask from a foundation model and fibrosis as % of lung volume."""
        return vision("segment_fibrosis_vfm", study_id)

    @server.tool()
    def segment_fibrosis_nnunet(study_id: str) -> dict:
        """Fibrosis mask from the nnU-Net baseline and fibrosis as % of lung volume."""
        return vision("segment_fibrosis_nnunet", study_id)

    @server.tool()
    def compare_findings(
        detection: NoduleDetectResult,
        segmentation: NoduleSegmentResult,
        screening: CtClipZeroShotResult,
    ) -> dict:
        """Deterministic cross-checks between the models (design.md table 4.2): findings with a
        confidence level and uncertainty flags. No model is run."""
        findings, flags, warnings = apply_rules(
            detection, segmentation, screening, settings.verifier
        )
        return CompareResult(
            study_id=detection.study_id,
            model=RULES_MODEL,
            status="ok",
            findings=findings,
            uncertainty_flags=flags,
            warnings=warnings,
        ).model_dump(mode="json")

    @server.tool()
    def search_guidelines(study_id: str, query: str) -> dict:
        """Passages of the Lung-RADS, Fleischner and IPF guidelines for a query, with a citation
        (document, section, PDF page). Quote only citations returned here."""
        case_dir(settings, study_id)
        rag = settings.rag
        inp = GuidelineQuery(
            study_id=study_id,
            query=query,
            rag_dir=settings.storage_dir / "rag" / "index",
            models_dir=settings.data_dir / "models" / "rag",
            top_k=rag.top_k,
            rerank=rag.rerank,
            candidates=rag.candidates,
            device=rag.device,
        )
        return run_tool("search_guidelines", inp).model_dump(mode="json")

    return server


def main() -> None:
    """stdio server for an external MCP client."""
    setup_safe_logging()
    build_server(load_settings()).run("stdio")

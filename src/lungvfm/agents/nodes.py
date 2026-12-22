"""The agents of design.md table 4.1 as graph nodes."""

import json
from pathlib import Path

from langgraph.types import interrupt

from lungvfm.agents.llm import LLMClient, parse_json_list
from lungvfm.agents.report import (
    check_numbers,
    check_placement,
    check_required,
    forbidden_claims,
    missing_flags,
    render,
    thousands_separated,
    unknown_citations,
    unsupported_numbers,
)
from lungvfm.agents.state import CaseState
from lungvfm.config import Settings
from lungvfm.schemas import (
    CtClipZeroShotResult,
    DraftReport,
    NoduleDetectResult,
    NoduleSegmentResult,
    ReviewDecision,
)
from lungvfm.tool_io import GuidelineQuery, NoduleSegmentInput, ToolInput
from lungvfm.tools import TOOL_REGISTRY, run_tool
from lungvfm.verify.rules import boxes_without_mask, compare_findings

MAX_REVISIONS = 2


def report_context(state: CaseState) -> dict:
    """Every value a report may quote, keyed by placeholder group."""
    context = {f["id"]: f["values"] for f in state["findings"]}
    fibrosis = state["model_outputs"]["segment_fibrosis_vfm"]
    context["fibrosis"] = {"percent": fibrosis["fibrosis_percent"]}
    # Citations come from the search result, so the Writer cites with {guideline_N.citation}
    for number, hit in enumerate(state["guideline_hits"], start=1):
        context[f"guideline_{number}"] = {"citation": hit["citation"]}
    # Without a segmentation result the count is unknown, not zero
    segmented = state["model_outputs"]["segment_nodule_medsam2"]["status"] in ("ok", "stub")
    outputs = state["model_outputs"]
    detection = NoduleDetectResult(**outputs["detect_nodules"])
    segmentation = NoduleSegmentResult(**outputs["segment_nodule_medsam2"])
    detected = detection.has_result
    context["summary"] = {
        "nodule_count": len(state["findings"]) if segmented else None,
        "detected_count": len(detection.boxes) if detected else None,
        "boxes_without_mask": (
            len(boxes_without_mask(detection, segmentation)) if detected else None
        ),
    }
    return context


class Agents:
    def __init__(self, settings: Settings, llm: LLMClient):
        self.settings = settings
        self.llm = llm

    def case_dir(self, study_id: str) -> Path:
        return self.settings.storage_dir / "cases" / study_id

    def claims(self, text: str, citations: list[str] | None = None) -> list[str]:
        """Diagnosis sentences; only citations really returned by the guideline search exempt."""
        return forbidden_claims(
            text, self.settings.forbidden_claims, self.settings.claim_hedges, citations
        )

    def supervisor(self, state: CaseState) -> dict:
        task = state.get("task", "full_read")
        return {
            "task": task,
            # "qa" and "experiment" are added in later steps
            "status": "processing" if task == "full_read" else "failed",
            "model_outputs": {},
            "findings": [],
            "uncertainty_flags": [],
            "guideline_hits": [],
            "critic_issues": [],
            "verifier_warnings": [],
            "revision_count": 0,
            "review": None,
        }

    def vision_orchestrator(self, state: CaseState) -> dict:
        study_id = state["study_id"]
        base = {
            "study_id": study_id,
            "image_path": state["preprocess"]["image_path"],
            "output_dir": self.case_dir(study_id),
            "truth_root": self.settings.storage_dir / "demo",
            "synthetic": state["preprocess"].get("synthetic", False),
            "models_dir": self.settings.data_dir / "models",
            "device": self.settings.device,
            "detector_score_threshold": self.settings.detector.score_threshold,
        }
        inp = ToolInput(**base)
        screening = run_tool("screen_ct_clip", inp)
        lobes = run_tool("segment_lobes_vfm", inp)
        detection = run_tool("detect_nodules", inp)
        if detection.has_result:
            # Box prompts come from the detector, never from the LLM
            segmentation = run_tool(
                "segment_nodule_medsam2",
                NoduleSegmentInput(**base, boxes=detection.boxes, lobe_mask_path=lobes.mask_path),
            )
        else:
            segmentation = NoduleSegmentResult(
                study_id=study_id,
                model=TOOL_REGISTRY["segment_nodule_medsam2"].model,
                status="model_unavailable",
                warnings=["No boxes: the detector produced no result."],
            )
        fibrosis = run_tool("segment_fibrosis_vfm", inp)
        outputs = {
            "screen_ct_clip": screening,
            "segment_lobes_vfm": lobes,
            "detect_nodules": detection,
            "segment_nodule_medsam2": segmentation,
            "segment_fibrosis_vfm": fibrosis,
        }
        dumped = {name: result.model_dump(mode="json") for name, result in outputs.items()}
        path = self.case_dir(study_id) / "model_outputs.json"
        path.write_text(json.dumps(dumped, indent=2), encoding="utf-8")
        return {"model_outputs": dumped, "screening": dumped["screen_ct_clip"]}

    def verifier(self, state: CaseState) -> dict:
        outputs = state["model_outputs"]
        findings, flags, warnings = compare_findings(
            NoduleDetectResult(**outputs["detect_nodules"]),
            NoduleSegmentResult(**outputs["segment_nodule_medsam2"]),
            CtClipZeroShotResult(**outputs["screen_ct_clip"]),
            self.settings.verifier,
        )
        return {
            "findings": [f.model_dump(mode="json") for f in findings],
            "uncertainty_flags": [f.model_dump(mode="json") for f in flags],
            "verifier_warnings": warnings,
        }

    def guideline(self, state: CaseState) -> dict:
        query = "lung nodule follow-up recommendation"
        rag = self.settings.rag
        result = run_tool(
            "search_guidelines",
            GuidelineQuery(
                study_id=state["study_id"],
                query=query,
                rag_dir=self.settings.storage_dir / "rag" / "index",
                models_dir=self.settings.data_dir / "models" / "rag",
                top_k=rag.top_k,
                rerank=rag.rerank,
                candidates=rag.candidates,
                device=rag.device,
            ),
        )
        outputs = state["model_outputs"] | {"search_guidelines": result.model_dump(mode="json")}
        return {
            "model_outputs": outputs,
            "guideline_hits": [h.model_dump(mode="json") for h in result.hits],
        }

    def _simulated(self, state: CaseState) -> bool:
        return any(o["status"] == "stub" for o in state["model_outputs"].values())

    def writer(self, state: CaseState) -> dict:
        outputs = state["model_outputs"]
        simulated = self._simulated(state)
        template = self.llm.generate(
            "writer",
            {
                "simulated": simulated,
                "finding_ids": [f["id"] for f in state["findings"]],
                "nodules_available": outputs["segment_nodule_medsam2"]["status"] in ("ok", "stub"),
                "detected_available": outputs["detect_nodules"]["status"] in ("ok", "stub"),
                "fibrosis_available": outputs["segment_fibrosis_vfm"]["status"] in ("ok", "stub"),
                "flags": state["uncertainty_flags"],
                "guideline_hits": state["guideline_hits"],
                "issues": state["critic_issues"],
            },
        )
        draft = DraftReport(
            template=template,
            text=render(template, report_context(state)),
            llm=self.llm.info,
            simulated=simulated,
        )
        # A call made because of critic issues counts as a revision
        revisions = state["revision_count"] + bool(state["critic_issues"])
        return {"draft_report": draft.model_dump(mode="json"), "revision_count": revisions}

    def critic(self, state: CaseState) -> dict:
        draft = state["draft_report"]
        # Hard rules run in code, so they hold whatever the LLM answers
        issues = check_numbers(draft["template"], report_context(state))
        issues += check_placement(draft["template"])
        issues += check_required(draft["text"], state["uncertainty_flags"], draft["simulated"])
        citations = [h["citation"] for h in state["guideline_hits"]]
        issues += [
            f"Khẳng định chẩn đoán không được phép: {sentence}"
            for sentence in self.claims(draft["text"], citations)
        ]
        issues += [
            f"Trích dẫn không có trong kết quả tìm hướng dẫn: {c}"
            for c in unknown_citations(draft["text"], citations)
        ]
        answer = self.llm.generate(
            "critic",
            {
                "report": draft["text"],
                "flags": state["uncertainty_flags"],
                "simulated": draft["simulated"],
            },
        )
        issues += parse_json_list(answer)
        update = {"critic_issues": issues}
        if not issues or state["revision_count"] >= MAX_REVISIONS:
            update["status"] = "awaiting_review"
        return update

    def human_review(self, state: CaseState) -> dict:
        decision = ReviewDecision(
            **interrupt({"study_id": state["study_id"], "report": state["draft_report"]["text"]})
        )
        final_text = decision.edited_text
        if final_text is None:
            final_text = state["draft_report"]["text"]
        # The doctor has the last word: mismatches in edits are recorded, not blocked
        edited_numbers = unsupported_numbers(final_text, report_context(state))
        review = decision.model_dump(mode="json") | {
            "final_text": final_text,
            "unsupported_numbers": edited_numbers,
            "thousands_separated": thousands_separated(final_text),
            # Claims the doctor wrote are recorded; CaseRunner.review refuses the AI's own
            "forbidden_claims": self.claims(final_text),
            # A doctor may drop a flag, but the record keeps which ones
            "missing_flags": missing_flags(final_text, state["uncertainty_flags"]),
        }
        status = "approved" if decision.approved else "failed"
        path = self.case_dir(state["study_id"]) / "report.json"
        record = {
            "draft": state["draft_report"],
            "critic_issues": state["critic_issues"],
            "uncertainty_flags": state["uncertainty_flags"],
            "verifier_warnings": state["verifier_warnings"],
            "review": review,
            "status": status,
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"review": review, "status": status}

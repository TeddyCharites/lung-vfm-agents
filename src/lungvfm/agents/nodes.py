"""The agents of design.md table 4.1 as graph nodes."""

import json
from pathlib import Path

from langgraph.types import interrupt

from lungvfm.agents.llm import LLMClient, LLMOutputError, parse_json_list
from lungvfm.agents.report import (
    DISCLAIMER,
    PLACEHOLDER,
    SECTIONS,
    SIMULATED_LABEL,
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
from lungvfm.mcp_server.client import ToolClient
from lungvfm.mcp_server.server import build_server
from lungvfm.safelog import redact
from lungvfm.schemas import (
    CtClipZeroShotResult,
    DraftReport,
    Finding,
    NoduleDetectResult,
    NoduleSegmentResult,
    ReviewDecision,
    RunConfig,
    UncertaintyFlag,
)
from lungvfm.tools import TOOL_REGISTRY
from lungvfm.verify.rules import CASE_FLAG_MESSAGES, boxes_without_mask, compare_findings

MAX_REVISIONS = 2
MAX_QUESTION = 500
BRANCHES = ["nodule", "fibrosis"]
REFUSED_ANSWER = (
    "Không trả lời được: câu trả lời của LLM không qua bước kiểm tra số liệu và chẩn đoán."
)


def not_run(name: str, study_id: str, reason: str) -> dict:
    """The result of a tool that this run did not call: no results, and why."""
    tool = TOOL_REGISTRY[name]
    return tool.result_type(
        study_id=study_id, model=tool.model, status="model_unavailable", warnings=[reason]
    ).model_dump(mode="json")


def run_config(state: CaseState) -> RunConfig:
    return RunConfig(**(state.get("run_config") or {}))


# Measurements a report or an answer may quote; scores and box agreement are not for the doctor's
# text, where they would read as a confidence
HIDDEN_KEYS = ("box_source", "detector_score", "mask_box_iou", "mask_outside_box_fraction",
               "nodule_type")  # fmt: skip
NOT_REQUESTED = "This branch was not requested."


def quotable(context: dict) -> list[str]:
    return [
        f"{group}.{key}"
        for group, values in context.items()
        for key, value in values.items()
        if value is not None and key not in HIDDEN_KEYS
    ]


def fibrosis_output(outputs: dict) -> dict:
    """The foundation-model result; in a baseline run, the nnU-Net one."""
    vfm = outputs["segment_fibrosis_vfm"]
    if vfm["status"] in ("ok", "stub"):
        return vfm
    return outputs.get("segment_fibrosis_nnunet", vfm)


def guideline_query(findings: list[dict]) -> str:
    """Built by code from the findings, so no LLM chooses what is searched."""
    if not findings:
        return "lung nodule follow-up recommendation"
    largest = max(findings, key=lambda f: f["values"]["mean_diameter_mm"])["values"]
    kind = {"solid": "solid", "part_solid": "part-solid", "ground_glass": "ground glass"}
    count = "multiple" if len(findings) > 1 else "solitary"
    return (
        f"{count} {kind.get(largest['nodule_type'], 'pulmonary')} nodule "
        f"{round(largest['mean_diameter_mm'])} mm follow-up recommendation"
    )


def report_context(state: CaseState) -> dict:
    """Every value a report may quote, keyed by placeholder group."""
    context = {f["id"]: f["values"] for f in state["findings"]}
    fibrosis = fibrosis_output(state["model_outputs"])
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
        self.tools = ToolClient(build_server(settings))

    def case_dir(self, study_id: str) -> Path:
        return self.settings.storage_dir / "cases" / study_id

    def claims(self, text: str, citations: list[str] | None = None) -> list[str]:
        """Diagnosis sentences; only citations really returned by the guideline search exempt."""
        return forbidden_claims(
            text, self.settings.forbidden_claims, self.settings.claim_hedges, citations
        )

    def supervisor(self, state: CaseState) -> dict:
        task = state.get("task", "full_read")
        if task == "qa":
            return {"task": task}  # answered from the stored results, nothing is re-run
        return {
            "task": task,
            "run_config": run_config(state).model_dump(),
            # "experiment" is run by the scripts in eval/, not by this graph
            "status": "processing" if task == "full_read" else "failed",
            "model_outputs": {},
            "findings": [],
            "uncertainty_flags": [],
            "guideline_hits": [],
            "critic_issues": [],
            "verifier_warnings": [],
            "revision_count": 0,
            "draft_report": None,
            "review": None,
            "draft_warnings": [],
        }

    # ---------- vision ----------
    def _precomputed(self, study_id: str) -> dict | None:
        """Vision outputs exported with a demo case (design.md 4.11): no vision model is run."""
        folder = self.case_dir(study_id)
        path = folder / "precomputed.json"
        if not path.is_file():
            return None
        outputs = json.loads(path.read_text(encoding="utf-8"))
        for output in outputs.values():
            if output.get("mask_path"):  # stored as a bare file name
                output["mask_path"] = str(folder / Path(output["mask_path"]).name)
            output["study_id"] = study_id
        return outputs

    def _run_vision(self, state: CaseState, branches: list[str]) -> dict:
        study_id = state["study_id"]
        stored = self._precomputed(study_id)
        if stored is not None:
            return {"model_outputs": stored, "screening": stored["screen_ct_clip"]}
        models = run_config(state).models
        vfm, baseline = models in ("vfm", "both"), models in ("baseline", "both")
        unwanted = "Not part of this run configuration."
        skipped = NOT_REQUESTED

        def call(name: str, wanted: bool, reason: str = unwanted, **arguments) -> dict:
            if not wanted:
                return not_run(name, study_id, reason)
            return self.tools.call(name, study_id=study_id, **arguments)

        nodules = "nodule" in branches
        outputs = {"screen_ct_clip": call("screen_ct_clip", vfm)}
        outputs["segment_lobes"] = call("segment_lobes", nodules, skipped)
        outputs["detect_nodules"] = call("detect_nodules", nodules, skipped)
        detection = NoduleDetectResult(**outputs["detect_nodules"])
        if detection.has_result and vfm:
            # Box prompts come from the detector, never from the LLM
            outputs["segment_nodule_medsam2"] = call(
                "segment_nodule_medsam2", True, boxes=outputs["detect_nodules"]["boxes"]
            )
        else:
            reason = unwanted if not vfm else "No boxes: the detector produced no result."
            outputs["segment_nodule_medsam2"] = not_run("segment_nodule_medsam2", study_id, reason)
        fibrosis = "fibrosis" in branches
        outputs["segment_fibrosis_vfm"] = call(
            "segment_fibrosis_vfm", vfm and fibrosis, unwanted if not vfm else skipped
        )
        if baseline:
            outputs["segment_fibrosis_nnunet"] = call("segment_fibrosis_nnunet", fibrosis, skipped)
        path = self.case_dir(study_id) / "model_outputs.json"
        path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
        return {"model_outputs": outputs, "screening": outputs["screen_ct_clip"]}

    def vision_orchestrator(self, state: CaseState) -> dict:
        answer = self.llm.generate(
            "vision_orchestrator", {"task": state["task"], "available_branches": BRANCHES}
        )
        try:
            branches = [b for b in parse_json_list(answer) if b in BRANCHES]
        except LLMOutputError:
            branches = []
        # An unreadable or empty answer must not silently skip an analysis
        return self._run_vision(state, branches or BRANCHES)

    # ---------- cross-checks ----------
    def _compare(self, state: CaseState, rules: bool) -> dict:
        outputs = state["model_outputs"]
        segmentation = NoduleSegmentResult(**outputs["segment_nodule_medsam2"])
        if not rules:
            findings = [
                Finding(
                    id=f"nodule_{n.id}", type="nodule", values=n, confidence="not_assessed"
                ).model_dump(mode="json")
                for n in segmentation.nodules
            ]
            return {
                "findings": findings,
                "uncertainty_flags": self._skipped_flags(outputs),
                "verifier_warnings": [],
            }
        findings, flags, warnings = compare_findings(
            NoduleDetectResult(**outputs["detect_nodules"]),
            segmentation,
            CtClipZeroShotResult(**outputs["screen_ct_clip"]),
            self.settings.verifier,
        )
        return {
            "findings": [f.model_dump(mode="json") for f in findings],
            "uncertainty_flags": [f.model_dump(mode="json") for f in flags]
            + self._skipped_flags(outputs),
            "verifier_warnings": warnings,
        }

    def _skipped_flags(self, outputs: dict) -> list[dict]:
        """Set by code whatever the configuration: a report must say that an analysis was left
        out because the LLM did not ask for it."""
        if not any(NOT_REQUESTED in o.get("warnings", []) for o in outputs.values()):
            return []
        message = CASE_FLAG_MESSAGES["branch_skipped"]
        return [UncertaintyFlag(code="branch_skipped", message=message).model_dump(mode="json")]

    def verifier(self, state: CaseState) -> dict:
        return self._compare(state, run_config(state).agents != "multi_no_verifier")

    def guideline(self, state: CaseState) -> dict:
        result = self.tools.call(
            "search_guidelines",
            study_id=state["study_id"],
            query=guideline_query(state["findings"]),
        )
        outputs = state["model_outputs"] | {"search_guidelines": result}
        return {"model_outputs": outputs, "guideline_hits": result["hits"]}

    # ---------- writing ----------
    def _simulated(self, state: CaseState) -> bool:
        return any(o["status"] == "stub" for o in state["model_outputs"].values())

    def _passages(self, state: CaseState) -> list[dict]:
        if not self.settings.llm.send_guideline_text:
            return []
        return [
            {"placeholder": f"{{guideline_{n}.citation}}", "text": h["text"]}
            for n, h in enumerate(state["guideline_hits"], start=1)
        ]

    def _writer_variables(self, state: CaseState) -> dict:
        """JSON only: statuses, flag texts, guideline passages and placeholder NAMES. No values,
        no paths, no image."""
        outputs = state["model_outputs"]
        simulated = self._simulated(state)
        context = report_context(state)
        ready = ("ok", "stub")
        previous = state.get("draft_report")
        return {
            "simulated": simulated,
            "required_lines": [DISCLAIMER] + ([SIMULATED_LABEL] if simulated else []),
            "sections": SECTIONS,
            "placeholders": quotable(context),
            "finding_ids": [f["id"] for f in state["findings"]],
            "nodules_available": outputs["segment_nodule_medsam2"]["status"] in ready,
            "detected_available": outputs["detect_nodules"]["status"] in ready,
            "fibrosis_available": fibrosis_output(outputs)["status"] in ready,
            "flags": state["uncertainty_flags"],
            "guideline_hits": [{"citation": h["citation"]} for h in state["guideline_hits"]],
            "guideline_passages": self._passages(state),
            "issues": state["critic_issues"],
            "previous_template": previous["template"] if previous else None,
        }

    def _draft(self, state: CaseState, template: str) -> dict:
        return DraftReport(
            template=template,
            text=render(template, report_context(state)),
            llm=self.llm.info,
            simulated=self._simulated(state),
        ).model_dump(mode="json")

    def writer(self, state: CaseState) -> dict:
        template = self.llm.generate("writer", self._writer_variables(state))
        # A call made because of critic issues counts as a revision
        revisions = state["revision_count"] + bool(state["critic_issues"])
        draft = self._draft(state, template)
        update = {"draft_report": draft, "revision_count": revisions}
        if run_config(state).agents == "multi_no_critic":
            update["status"] = "awaiting_review"
            update["draft_warnings"] = self._code_issues(state, draft)
        return update

    def _code_issues(self, state: CaseState, draft: dict) -> list[str]:
        """Hard rules run in code, so they hold whatever the LLM answers."""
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
        return issues

    def critic(self, state: CaseState) -> dict:
        draft = state["draft_report"]
        issues = self._code_issues(state, draft)
        answer = self.llm.generate(
            "critic",
            {
                "report": draft["text"],
                "flags": state["uncertainty_flags"],
                "simulated": draft["simulated"],
            },
        )
        try:
            issues += parse_json_list(answer)
        except LLMOutputError:
            # The code checks above still hold; the doctor is told the second layer failed
            issues.append("Critic LLM trả sai định dạng: phần kiểm tra bằng LLM chưa chạy.")
        update = {"critic_issues": issues}
        if not issues or state["revision_count"] >= MAX_REVISIONS:
            update["status"] = "awaiting_review"
        return update

    # ---------- one agent with every tool (A1) ----------
    def single_agent(self, state: CaseState) -> dict:
        """The LLM picks the tools, code runs them; no Verifier rules and no Critic. Numbers still
        go through placeholders, so it differs from the multi-agent run by architecture only."""
        answer = self.llm.generate("single_agent", {"step": "plan", "tools": self.tools.tools()})
        try:
            planned = set(parse_json_list(answer))
        except LLMOutputError:
            planned = set(self.tools.tools())  # an unreadable plan runs everything
        branches = [
            branch
            for branch, names in (
                ("nodule", {"detect_nodules", "segment_nodule_medsam2"}),
                ("fibrosis", {"segment_fibrosis_vfm", "segment_fibrosis_nnunet"}),
            )
            if planned & names
        ]
        state = state | self._run_vision(state, branches)
        state = state | self._compare(state, rules=False)
        state["guideline_hits"] = []
        if "search_guidelines" in planned:
            state = state | self.guideline(state)
        template = self.llm.generate(
            "single_agent", {"step": "write"} | self._writer_variables(state)
        )
        keys = ("model_outputs", "screening", "findings", "uncertainty_flags",
                "verifier_warnings", "guideline_hits")  # fmt: skip
        draft = self._draft(state, template)
        return {k: state[k] for k in keys} | {
            "draft_report": draft,
            "draft_warnings": self._code_issues(state, draft),
            "status": "awaiting_review",
        }

    # ---------- questions about a finished case ----------
    def qa(self, state: CaseState) -> dict:
        context = report_context(state)
        citations = [h["citation"] for h in state["guideline_hits"]]
        template = self.llm.generate(
            "qa",
            {
                # free text typed by a person: paths and identifiers are masked before sending
                "question": redact(state["question"][:MAX_QUESTION]),
                "finding_ids": [f["id"] for f in state["findings"]],
                "placeholders": quotable(context),
                "flags": state["uncertainty_flags"],
                "report_template": state["draft_report"]["template"],
                "guideline_passages": self._passages(state),
            },
        )
        answer = render(template, context)
        # Same hard rules as the report: an answer that fails them is not shown
        refused = (
            check_numbers(template, context)
            or check_placement(template)
            or set(PLACEHOLDER.findall(template)) - set(quotable(context))
            or self.claims(answer, citations)
            or unknown_citations(answer, citations)
        )
        return {"answer": REFUSED_ANSWER if refused else answer}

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

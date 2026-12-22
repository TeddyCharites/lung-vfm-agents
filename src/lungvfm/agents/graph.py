"""LangGraph wiring (design.md figure 4.1) and helpers to run one case."""

import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from lungvfm.agents.llm import LLMClient, get_llm
from lungvfm.agents.nodes import Agents
from lungvfm.agents.report import kept_sentences, missing_lines, missing_sections
from lungvfm.agents.state import CaseState
from lungvfm.config import Settings
from lungvfm.io.nifti import read_image, write_image
from lungvfm.synthetic import is_synthetic_file


class ApprovalRejected(ValueError):
    """The text cannot be approved; the case stays in review."""

    def __init__(
        self,
        missing: list[str],
        sections: list[str] | None = None,
        claims: list[str] | None = None,
    ):
        self.missing = missing  # mandatory lines that were lost
        self.sections = sections or []  # mandatory sections that were lost
        self.claims = claims or []  # diagnosis sentences written by the AI and still there
        reasons = [
            f"{problem}: " + "; ".join(f"“{name}”" for name in names)
            for problem, names in (
                ("thiếu dòng", self.missing),
                ("thiếu mục", self.sections),
                ("còn câu khẳng định chẩn đoán do AI soạn", self.claims),
            )
            if names
        ]
        reason = "báo cáo " + ", ".join(reasons) if reasons else "báo cáo đang trống."
        super().__init__(f"Không thể duyệt, {reason}")


class ImageReadError(ValueError):
    """The uploaded file is not a readable image."""


class CaseRunner:
    def __init__(self, settings: Settings, llm: LLMClient | None = None):
        self.agents = Agents(settings, llm or get_llm(settings.llm_mode))
        self.graph = self._build()

    def _build(self):
        a = self.agents
        graph = StateGraph(CaseState)
        for name in (
            "supervisor",
            "vision_orchestrator",
            "verifier",
            "guideline",
            "writer",
            "critic",
            "human_review",
        ):
            graph.add_node(name, getattr(a, name))
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            lambda s: "vision_orchestrator" if s["status"] == "processing" else END,
            ["vision_orchestrator", END],
        )
        graph.add_edge("vision_orchestrator", "verifier")
        graph.add_edge("verifier", "guideline")
        graph.add_edge("guideline", "writer")
        graph.add_edge("writer", "critic")
        graph.add_conditional_edges(
            "critic",
            lambda s: "human_review" if s["status"] == "awaiting_review" else "writer",
            ["writer", "human_review"],
        )
        graph.add_edge("human_review", END)
        return graph.compile(checkpointer=MemorySaver())

    @staticmethod
    def _config(study_id: str) -> dict:
        return {"configurable": {"thread_id": study_id}}

    def start(self, image_path: Path) -> CaseState:
        """Register a NIfTI case under a pseudonymous id and run until human review."""
        study_id = f"CT-{uuid.uuid4().hex[:8]}"
        stored = self.agents.case_dir(study_id) / "ct.nii.gz"
        # Rewriting drops the uploaded file name, which may identify the patient
        try:
            image = read_image(image_path)
            synthetic = is_synthetic_file(image_path)
        except Exception as error:
            # "from None": the original message may contain the file name
            raise ImageReadError(type(error).__name__) from None
        write_image(image, stored)
        state = {
            "study_id": study_id,
            "task": "full_read",
            "run_config": {"models": "vfm", "agents": "multi"},
            "preprocess": {
                "image_path": str(stored),
                "anonymized": "not_applicable",
                "synthetic": synthetic,
            },
        }
        self.graph.invoke(state, self._config(study_id))
        return self.state(study_id)

    def state(self, study_id: str) -> CaseState:
        return self.graph.get_state(self._config(study_id)).values

    def review(self, study_id: str, decision: dict) -> CaseState:
        if decision.get("approved"):
            state = self.state(study_id)
            draft = state["draft_report"]
            citations = [h["citation"] for h in state["guideline_hits"]]
            text = decision.get("edited_text")
            if text is None:  # approving the draft unchanged
                text = draft["text"]
            if not text.strip():
                raise ApprovalRejected([])
            missing = missing_lines(text, draft["simulated"])
            sections = missing_sections(text)
            # The doctor may state a diagnosis, but may not sign off one the AI wrote
            claims = kept_sentences(
                self.agents.claims(text, citations), self.agents.claims(draft["text"], citations)
            )
            if missing or sections or claims:
                raise ApprovalRejected(missing, sections, claims)
        self.graph.invoke(Command(resume=decision), self._config(study_id))
        return self.state(study_id)

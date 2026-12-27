"""LangGraph wiring (design.md figure 4.1) and helpers to run one case."""

import json
import shutil
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from lungvfm.agents.llm import LLMClient, get_llm
from lungvfm.agents.nodes import Agents, report_context
from lungvfm.agents.report import kept_sentences, missing_lines, missing_sections, unsafe_lines
from lungvfm.agents.state import CaseState
from lungvfm.config import Settings
from lungvfm.io.nifti import read_image, write_image
from lungvfm.schemas import RunConfig
from lungvfm.synthetic import is_synthetic_file


class ApprovalRejected(ValueError):
    """The text cannot be approved; the case stays in review."""

    def __init__(
        self,
        missing: list[str],
        sections: list[str] | None = None,
        claims: list[str] | None = None,
        unsafe: list[str] | None = None,
    ):
        self.missing = missing  # mandatory lines that were lost
        self.sections = sections or []  # mandatory sections that were lost
        self.claims = claims or []  # diagnosis sentences written by the AI and still there
        self.unsafe = unsafe or []  # AI lines with unchecked numbers, units or citations
        reasons = [
            f"{problem}: " + "; ".join(f"“{name}”" for name in names)
            for problem, names in (
                ("thiếu dòng", self.missing),
                ("thiếu mục", self.sections),
                ("còn câu khẳng định chẩn đoán do AI soạn", self.claims),
                ("còn dòng AI soạn có số, đơn vị hoặc trích dẫn sai", self.unsafe),
            )
            if names
        ]
        reason = "báo cáo " + ", ".join(reasons) if reasons else "báo cáo đang trống."
        super().__init__(f"Không thể duyệt, {reason}")


class ImageReadError(ValueError):
    """The uploaded file is not a readable image."""


class ReviewStateError(ValueError):
    """The case does not exist or is not waiting for review."""


def route_task(state: CaseState) -> str:
    if state["task"] == "qa":
        return "qa"
    if state["status"] != "processing":
        return END
    return "single_agent" if state["run_config"]["agents"] == "single" else "vision_orchestrator"


class CaseRunner:
    def __init__(
        self, settings: Settings, llm: LLMClient | None = None, checkpointer=None, database=None
    ):
        self.agents = Agents(settings, llm or get_llm(settings))
        self.checkpointer = checkpointer or MemorySaver()
        self.database = database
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
            "single_agent",
            "qa",
        ):
            graph.add_node(name, getattr(a, name))
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor", route_task, ["vision_orchestrator", "single_agent", "qa", END]
        )
        graph.add_edge("single_agent", "human_review")
        graph.add_edge("qa", END)
        graph.add_edge("vision_orchestrator", "verifier")
        graph.add_edge("verifier", "guideline")
        graph.add_edge("guideline", "writer")
        graph.add_conditional_edges(
            "writer",
            lambda s: "human_review" if s["status"] == "awaiting_review" else "critic",
            ["critic", "human_review"],
        )
        graph.add_conditional_edges(
            "critic",
            lambda s: "human_review" if s["status"] == "awaiting_review" else "writer",
            ["writer", "human_review"],
        )
        graph.add_edge("human_review", END)
        return graph.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _config(study_id: str) -> dict:
        return {"configurable": {"thread_id": study_id}}

    def start(self, image_path: Path, run_config: dict | None = None) -> CaseState:
        """Register a NIfTI case under a pseudonymous id and run until human review."""
        config = RunConfig(**(run_config or {})).model_dump()  # reject before any work
        study_id = self.register(image_path)
        return self.run(study_id, config)

    def register(self, image_path: Path) -> str:
        """Store the image of a new case and return its pseudonymous id."""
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
        meta = {"synthetic": synthetic, "spacing_mm": list(image.GetSpacing())}
        (stored.parent / "case.json").write_text(json.dumps(meta), encoding="utf-8")
        if self.database:
            self.database.add_study(study_id, synthetic, image.GetSpacing())
        return study_id

    def start_demo(self, demo_case: Path, run_config: dict | None = None) -> CaseState:
        """A case exported by scripts/export_demo.py: its vision results are reused, the agents
        run now."""
        study_id = f"CT-{uuid.uuid4().hex[:8]}"
        folder = self.agents.case_dir(study_id)
        shutil.copytree(demo_case, folder)
        if self.database:
            meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
            self.database.add_study(study_id, meta["synthetic"], meta["spacing_mm"])
        return self.run(study_id, run_config)

    def export_demo(self, study_id: str, target: Path) -> None:
        """Write what start_demo needs. Paths are stored as bare file names."""
        state = self.state(study_id)
        if not state.get("model_outputs"):
            raise ReviewStateError("Ca chưa được phân tích.")
        source = self.agents.case_dir(study_id)
        target.mkdir(parents=True, exist_ok=False)
        outputs = json.loads((source / "model_outputs.json").read_text(encoding="utf-8"))
        names = ["ct.nii.gz", "case.json"]
        for output in outputs.values():
            if output.get("mask_path"):
                name = Path(output["mask_path"]).name
                output["mask_path"] = name
                names.append(name)
        for name in names:
            shutil.copy(source / name, target / name)
        (target / "precomputed.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")

    def run(self, study_id: str, run_config: dict | None = None) -> CaseState:
        """Analyse a registered case up to human review."""
        config = RunConfig(**(run_config or {})).model_dump()
        folder = self.agents.case_dir(study_id)
        if not (folder / "case.json").is_file():
            raise ReviewStateError("Ca không tồn tại.")
        if self.state(study_id).get("status") == "approved":
            raise ReviewStateError("Ca đã duyệt, không phân tích lại.")
        meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
        state = {
            "study_id": study_id,
            "task": "full_read",
            "run_config": config,
            "preprocess": {
                "image_path": str(folder / "ct.nii.gz"),
                "anonymized": "not_applicable",
                "synthetic": meta["synthetic"],
            },
        }
        seen = len(self.agents.llm.traces)
        self.graph.invoke(state, self._config(study_id))
        result = self.state(study_id)
        if self.database:
            self.database.record_run(result, self.agents.llm.traces[seen:])
        return result

    def ask(self, study_id: str, question: str) -> str:
        """Answer from the stored results, on a thread of its own so the review stays pending."""
        state = self.state(study_id)
        if not state.get("draft_report"):
            raise ReviewStateError("Ca chưa được phân tích.")
        seen = len(self.agents.llm.traces)
        answered = self.graph.invoke(
            dict(state) | {"task": "qa", "question": question}, self._config(f"{study_id}:qa")
        )
        if self.database:
            self.database.add_traces(study_id, self.agents.llm.traces[seen:])
        return answered["answer"]

    def state(self, study_id: str) -> CaseState:
        return self.graph.get_state(self._config(study_id)).values

    def review(self, study_id: str, decision: dict) -> CaseState:
        state = self.state(study_id)
        if state.get("status") != "awaiting_review":
            raise ReviewStateError("Ca này không ở trạng thái chờ duyệt.")
        if decision.get("approved"):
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
            # Whatever the configuration, the AI's own unchecked lines cannot be signed off
            unsafe = kept_sentences(
                text.splitlines(),
                unsafe_lines(draft["template"], draft["text"], report_context(state), citations),
            )
            if missing or sections or claims or unsafe:
                raise ApprovalRejected(missing, sections, claims, unsafe)
        self.graph.invoke(Command(resume=decision), self._config(study_id))
        result = self.state(study_id)
        if self.database:
            self.database.record_review(result)
        return result

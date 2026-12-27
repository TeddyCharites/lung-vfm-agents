"""FastAPI service of design.md table 4.5.

  uv run uvicorn lungvfm.api.main:app

It listens on localhost by default. Before exposing it, set GRADIO_USER and GRADIO_PASSWORD:
every endpoint then asks for them (HTTP basic authentication).
"""

import secrets
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from lungvfm.agents.graph import ApprovalRejected, CaseRunner, ImageReadError, ReviewStateError
from lungvfm.agents.llm import LLMOutputError, LLMQuotaError
from lungvfm.config import Settings, load_settings
from lungvfm.mcp_server.server import STUDY_ID
from lungvfm.schemas import ReviewDecision, RunConfig
from lungvfm.service import persistent_runner

MAX_UPLOAD_BYTES = 1 << 30


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_api(settings: Settings | None = None, runner: CaseRunner | None = None) -> FastAPI:
    api = FastAPI(title="lung-vfm-agents", description="Research tool, not for diagnosis.")

    @lru_cache(maxsize=1)
    def context() -> tuple[Settings, CaseRunner]:
        # Built on first use so that importing the module needs no configuration
        loaded = settings or load_settings()
        return loaded, runner or persistent_runner(loaded)

    basic = HTTPBasic(auto_error=False)

    def authorised(
        credentials: Annotated[HTTPBasicCredentials | None, Depends(basic)] = None,
    ) -> None:
        config = context()[0]
        if not config.gradio_user:
            return
        password = config.gradio_password.get_secret_value() if config.gradio_password else ""
        given = credentials or HTTPBasicCredentials(username="", password="")
        ok = secrets.compare_digest(given.username.encode(), config.gradio_user.encode())
        ok &= secrets.compare_digest(given.password.encode(), password.encode())
        if not ok:
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    def study(study_id: str, analysed: bool = True) -> dict:
        _, cases = context()
        if not STUDY_ID.fullmatch(study_id):
            raise HTTPException(404, "Unknown study")
        state = cases.state(study_id)
        if not state:
            if analysed or not (cases.agents.case_dir(study_id) / "case.json").is_file():
                raise HTTPException(404, "Unknown study, or not analysed yet")
        return state

    def on(error_type: type[Exception], status: int, detail: str | None = None) -> None:
        def handle(_: Request, error: Exception) -> JSONResponse:
            # Only our own messages are passed on; others may quote file names
            return JSONResponse({"detail": detail or str(error)}, status_code=status)

        api.add_exception_handler(error_type, handle)

    on(ApprovalRejected, 422)
    on(ReviewStateError, 409)
    on(ImageReadError, 400, "The file is not a readable CT image.")
    on(LLMQuotaError, 503, "The LLM quota is exhausted.")
    on(LLMOutputError, 502, "The LLM answer could not be read.")
    guard = [Depends(authorised)]

    @api.post("/studies", status_code=201, dependencies=guard)
    def upload(file: UploadFile) -> dict:
        name = (file.filename or "").lower()
        suffix = next((s for s in (".nii.gz", ".nii") if name.endswith(s)), None)
        if suffix is None:
            raise HTTPException(400, "Upload a .nii or .nii.gz file.")
        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large.")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / f"upload{suffix}"  # the client's file name is not kept
            with open(target, "wb") as handle:
                shutil.copyfileobj(file.file, handle)
            return {"study_id": context()[1].register(target)}

    @api.post("/studies/{study_id}/run", dependencies=guard)
    def run(study_id: str, config: RunConfig | None = None) -> dict:
        if study(study_id, analysed=False).get("status") == "approved":
            raise HTTPException(409, "An approved study is not analysed again.")
        state = context()[1].run(study_id, (config or RunConfig()).model_dump())
        return {"study_id": study_id, "status": state["status"]}

    @api.get("/studies/{study_id}", dependencies=guard)
    def summary(study_id: str) -> dict:
        state = study(study_id)
        return {
            "study_id": study_id,
            "status": state["status"],
            "run_config": state["run_config"],
            "tools": {n: o["status"] for n, o in state["model_outputs"].items()},
            "n_findings": len(state["findings"]),
        }

    @api.get("/studies/{study_id}/findings", dependencies=guard)
    def findings(study_id: str) -> dict:
        state = study(study_id)
        keys = ("findings", "uncertainty_flags", "verifier_warnings")
        return {k: state[k] for k in keys}

    @api.get("/studies/{study_id}/report", dependencies=guard)
    def report(study_id: str) -> dict:
        state = study(study_id)
        review = state.get("review")
        draft = state["draft_report"]
        return {
            "status": state["status"],
            "text": review["final_text"] if review else draft["text"],
            "simulated": draft["simulated"],
            "llm": draft["llm"],
            "critic_issues": state["critic_issues"],
        }

    @api.post("/studies/{study_id}/report/approve", dependencies=guard)
    def approve(study_id: str, decision: ReviewDecision) -> dict:
        study(study_id)
        state = context()[1].review(study_id, decision.model_dump())
        return {"study_id": study_id, "status": state["status"], "review": state["review"]}

    @api.post("/studies/{study_id}/chat", dependencies=guard)
    def chat(study_id: str, body: Question) -> dict:
        study(study_id)
        return {"answer": context()[1].ask(study_id, body.question)}

    @api.post("/experiments", dependencies=guard)
    def experiments() -> None:
        raise HTTPException(501, "Run experiments with the scripts in eval/.")

    return api


app = create_api()

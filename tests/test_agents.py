import json

import pytest

from lungvfm.agents.graph import CaseRunner, ReviewStateError
from lungvfm.agents.llm import (
    FakeLLM,
    GeminiLLM,
    LLMQuotaError,
    load_prompt,
)
from lungvfm.agents.nodes import REFUSED_ANSWER, guideline_query
from lungvfm.config import LlmSettings

APPROVE = {"approved": True, "reviewer": "bs-test"}


class SpyLLM(FakeLLM):
    """Records what each agent was asked, and lets one answer be replaced."""

    def __init__(self, **answers):
        super().__init__()
        self.answers = answers
        self.seen: list[tuple[str, dict]] = []

    def generate(self, prompt_name, variables):
        self.seen.append((prompt_name, variables))
        answer = super().generate(prompt_name, variables)
        replace = self.answers.get(prompt_name)
        return replace(answer, variables) if replace else answer

    def asked(self, name):
        return [v for n, v in self.seen if n == name]


def test_writer_receives_the_critic_feedback_and_its_previous_draft(settings, synthetic_ct):
    llm = SpyLLM(writer=lambda text, v: text if v["issues"] else text + "\nKích thước 99 mm.")
    state = CaseRunner(settings, llm).start(synthetic_ct)
    first, second = llm.asked("writer")
    assert first["issues"] == [] and first["previous_template"] is None
    assert any("99" in issue for issue in second["issues"])
    assert "99 mm" in second["previous_template"]
    assert state["critic_issues"] == [] and state["revision_count"] == 1


def test_nothing_but_json_without_values_or_paths_reaches_the_llm(settings, synthetic_ct):
    llm = SpyLLM()
    runner = CaseRunner(settings, llm)
    state = runner.start(synthetic_ct)
    sent = json.dumps([v for n, v in llm.seen if n == "writer"], ensure_ascii=False)
    assert str(settings.storage_dir) not in sent and "nii.gz" not in sent
    for finding in state["findings"]:
        assert str(finding["values"]["volume_mm3"]) not in sent  # names only, no numbers
        assert f"{finding['id']}.volume_mm3" in sent


@pytest.mark.parametrize("agents", ["single", "multi", "multi_no_verifier", "multi_no_critic"])
def test_every_agent_configuration_stops_at_review(settings, synthetic_ct, agents):
    llm = SpyLLM()
    runner = CaseRunner(settings, llm)
    state = runner.start(synthetic_ct, {"agents": agents})
    assert state["status"] == "awaiting_review" and len(state["findings"]) == 3
    names = {n for n, _ in llm.seen}
    assert ("critic" in names) == (agents in ("multi", "multi_no_verifier"))
    assert ("single_agent" in names) == (agents == "single")
    if agents in ("single", "multi_no_verifier"):
        assert state["uncertainty_flags"] == []
        assert all(f["confidence"] == "not_assessed" for f in state["findings"])
    assert runner.review(state["study_id"], APPROVE)["status"] == "approved"


def test_baseline_run_does_not_call_foundation_models(settings, synthetic_ct):
    state = CaseRunner(settings).start(synthetic_ct, {"models": "baseline"})
    outputs = state["model_outputs"]
    for name in ("screen_ct_clip", "segment_nodule_medsam2", "segment_fibrosis_vfm"):
        assert outputs[name]["status"] == "model_unavailable"
    assert outputs["segment_fibrosis_nnunet"]["status"] == "model_unavailable"
    assert state["findings"] == [] and outputs["detect_nodules"]["boxes"]


def test_an_unknown_configuration_is_refused_before_any_work(settings, synthetic_ct):
    runner = CaseRunner(settings)
    with pytest.raises(ValueError):
        runner.start(synthetic_ct, {"agents": "swarm"})
    assert not (settings.storage_dir / "cases").exists()


def test_the_llm_may_skip_a_branch_but_an_unreadable_answer_runs_everything(settings, synthetic_ct):
    llm = SpyLLM(vision_orchestrator=lambda *_: '["nodule"]')
    state = CaseRunner(settings, llm).start(synthetic_ct)
    assert state["model_outputs"]["segment_fibrosis_vfm"]["status"] == "model_unavailable"
    assert "branch_skipped" in {f["code"] for f in state["uncertainty_flags"]}
    assert "không được chạy" in state["draft_report"]["text"]
    llm = SpyLLM(vision_orchestrator=lambda *_: "I would run everything")
    state = CaseRunner(settings, llm).start(synthetic_ct)
    assert state["model_outputs"]["segment_fibrosis_vfm"]["status"] == "stub"


def test_review_needs_a_case_that_is_waiting(settings, synthetic_ct):
    runner = CaseRunner(settings)
    with pytest.raises(ReviewStateError):
        runner.review("CT-00000000", APPROVE)
    study_id = runner.start(synthetic_ct)["study_id"]
    runner.review(study_id, APPROVE)
    with pytest.raises(ReviewStateError):
        runner.review(study_id, APPROVE)


def test_questions_are_answered_from_stored_results_and_checked(settings, synthetic_ct):
    llm = SpyLLM()
    runner = CaseRunner(settings, llm)
    study_id = runner.start(synthetic_ct)["study_id"]
    before = len(llm.asked("vision_orchestrator"))
    answer = runner.ask(study_id, "Nốt lớn nhất?")
    diameter = runner.state(study_id)["findings"][0]["values"]["diameter_mm"]
    assert str(diameter) in answer
    assert len(llm.asked("vision_orchestrator")) == before  # no model was re-run
    assert runner.review(study_id, APPROVE)["status"] == "approved"  # review still pending
    bad_answers = (
        "Nốt này dài 42 mm.",
        "Bệnh nhân bị ung thư phổi.",
        "Nốt {nodule_1.id}: {nodule_1.diameter_mm} cm.",
        "Độ tin cậy {nodule_1.mask_box_iou}.",
    )
    for bad in bad_answers:
        llm.answers["qa"] = lambda *_, bad=bad: bad
        assert runner.ask(study_id, "?") == REFUSED_ANSWER


def test_guideline_query_follows_the_largest_nodule():
    findings = [
        {"values": {"mean_diameter_mm": 5.2, "nodule_type": "not_assessed"}},
        {"values": {"mean_diameter_mm": 8.6, "nodule_type": "ground_glass"}},
    ]
    assert guideline_query(findings) == (
        "multiple ground glass nodule 9 mm follow-up recommendation"
    )
    assert "lung nodule" in guideline_query([])


class ApiError(Exception):
    def __init__(self, code):
        self.code = code


class Response:
    text = '```json\n["a"]\n```'
    model_version = "gemini-test-001"
    usage_metadata = type("U", (), {"prompt_token_count": 7, "candidates_token_count": 3})()


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.models = self

    def generate_content(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def gemini(client, **kwargs):
    settings = LlmSettings(min_interval_s=0, max_retries=2)
    return GeminiLLM("key", settings, client=client, sleep=lambda s: None, **kwargs)


def test_gemini_sends_json_text_and_records_version_and_tokens():
    client = FakeClient(ApiError(503), Response())
    llm = gemini(client)
    assert llm.generate("critic", {"report": "x"}) == '["a"]'
    request = client.requests[-1]
    assert json.loads(request["contents"]) == {"report": "x"}
    assert request["config"]["response_mime_type"] == "application/json"
    assert llm.info.version == "gemini-test-001" and llm.calls == 2
    assert llm.traces[0]["tokens_in"] == 7 and llm.traces[0]["error"] is None
    with pytest.raises(TypeError):
        llm.generate("critic", {"image": object()})


def test_gemini_stops_on_quota_budget_and_other_errors():
    llm = gemini(FakeClient(*[ApiError(429)] * 3))
    with pytest.raises(LLMQuotaError):
        llm.generate("critic", {})
    llm = gemini(FakeClient(Response()), max_calls=0)
    with pytest.raises(LLMQuotaError):
        llm.generate("critic", {})
    client = FakeClient(ApiError(400), Response())
    with pytest.raises(ApiError):
        gemini(client).generate("critic", {})
    assert len(client.requests) == 1  # a bad request is not retried


@pytest.mark.parametrize("name", ["writer", "critic", "vision_orchestrator", "qa", "single_agent"])
def test_every_prompt_used_by_the_code_has_a_version(name):
    text, version = load_prompt(name)
    assert len(text) > 100 and version[0].isdigit()


def test_preprocessed_upload_becomes_the_case_the_tools_read(settings, synthetic_ct, monkeypatch):
    from lungvfm.mcp_server import server
    from lungvfm.mcp_server.client import ToolClient
    from lungvfm.schemas import PreprocessResult

    study = "CT-0123abcd"
    upload = settings.storage_dir / "cases" / study / "upload"
    upload.mkdir(parents=True)
    for name in ("scan.mhd", "scan.raw"):
        (upload / name).write_bytes(b"x")
    used = []

    def fake(source, output, config):
        used.append(source.name)
        return PreprocessResult(
            case_id="case-1", status="ok", spacing_mm=(1, 1, 1), image_path=str(synthetic_ct)
        )

    monkeypatch.setattr(server, "process_case", fake)
    client = ToolClient(server.build_server(settings))
    assert client.call("preprocess_ct", study_id=study)["status"] == "ok"
    assert used == ["scan.mhd"]  # not treated as a DICOM folder
    assert client.call("detect_nodules", study_id=study)["status"] == "model_unavailable"


def test_lobe_tool_writes_the_mask_and_names_the_lobes(tmp_path, synthetic_ct, monkeypatch):
    import SimpleITK as sitk

    from lungvfm import tools
    from lungvfm.preprocess.lungs import LungOutput
    from lungvfm.schemas import ModelInfo

    mask = sitk.ReadImage(str(synthetic_ct.parent / "lobes.nii.gz"))
    found = LungOutput(status="ok", model=ModelInfo(name="lungmask", version="t"),
                       lobe_mask=mask, lobe_volumes_ml={"RUL": 1.0, "LUL": 2.0})  # fmt: skip
    monkeypatch.setattr(tools, "segment_lungs", lambda *a, **k: found)
    inp = tools.ToolInput(study_id="s", image_path=synthetic_ct, output_dir=tmp_path,
                          truth_root=tmp_path)  # fmt: skip
    result = tools.segment_lobes(inp)
    assert result.status == "ok" and result.lobes == ["RUL", "LUL"]
    assert (tmp_path / "lobe_mask.nii.gz").is_file()


def test_network_errors_are_retried():
    import httpx

    client = FakeClient(httpx.ReadTimeout("slow"), httpx.ConnectError("down"), Response())
    assert gemini(client).generate("critic", {}) == '["a"]'
    assert len(client.requests) == 3

import json

import pytest
import SimpleITK as sitk

from lungvfm.agents.graph import ApprovalRejected, CaseRunner
from lungvfm.agents.llm import FakeLLM
from lungvfm.agents.nodes import report_context
from lungvfm.agents.report import DISCLAIMER, SIMULATED_LABEL, unsupported_numbers
from lungvfm.ui.app import status_text

APPROVE = {"approved": True, "reviewer": "bs-test"}


class WrongNumberLLM(FakeLLM):
    """Writes a hand-typed number for the first `bad_drafts` drafts."""

    def __init__(self, bad_drafts):
        super().__init__()
        self.bad_drafts = bad_drafts

    def generate(self, prompt_name, variables):
        text = super().generate(prompt_name, variables)
        if prompt_name == "writer" and self.bad_drafts > 0:
            self.bad_drafts -= 1
            text += "\nKích thước 99.9 mm."
        return text


def test_synthetic_case_until_approval(settings, synthetic_ct):
    runner = CaseRunner(settings)
    state = runner.start(synthetic_ct)

    assert state["status"] == "awaiting_review"
    assert state["critic_issues"] == [] and state["revision_count"] == 0
    assert runner.graph.get_state(runner._config(state["study_id"])).next == ("human_review",)

    truth = [6.0, 10.0, 14.0]
    for finding, diameter in zip(state["findings"], truth, strict=True):
        # within one in-plane voxel of the true size
        assert finding["values"]["diameter_mm"] == pytest.approx(diameter, abs=2.5)
        assert finding["values"]["detector_score"] is None
        assert finding["confidence"] == "not_assessed"
    assert [f["values"]["lobe"] for f in state["findings"]] == ["RUL", "RLL", "LUL"]
    statuses = {n: o["status"] for n, o in state["model_outputs"].items()}
    assert statuses.pop("search_guidelines") == "model_unavailable"
    assert set(statuses.values()) == {"stub"}

    text = state["draft_report"]["text"]
    assert DISCLAIMER in text and SIMULATED_LABEL in text
    assert unsupported_numbers(text, report_context(state)) == []

    state = runner.review(state["study_id"], APPROVE)
    assert state["status"] == "approved"
    saved = json.loads((runner.agents.case_dir(state["study_id"]) / "report.json").read_text())
    assert saved["review"]["reviewer"] == "bs-test"


def test_unknown_image_reports_unavailable(settings, tmp_path):
    image = sitk.Image(32, 32, 16, sitk.sitkInt16) - 800
    path = tmp_path / "real.nii.gz"
    sitk.WriteImage(image, str(path))

    state = CaseRunner(settings).start(path)

    assert {o["status"] for o in state["model_outputs"].values()} == {"model_unavailable"}
    assert state["findings"] == []
    text = state["draft_report"]["text"]
    assert "chưa sẵn sàng" in text and "không phát hiện nốt" not in text
    assert SIMULATED_LABEL not in text
    assert state["status"] == "awaiting_review"


@pytest.mark.parametrize(("bad_drafts", "revisions", "has_issues"), [(1, 1, False), (9, 2, True)])
def test_critic_revision_loop(settings, synthetic_ct, bad_drafts, revisions, has_issues):
    state = CaseRunner(settings, WrongNumberLLM(bad_drafts)).start(synthetic_ct)
    assert state["revision_count"] == revisions
    assert bool(state["critic_issues"]) is has_issues
    assert state["status"] == "awaiting_review"


@pytest.mark.parametrize("removed", [DISCLAIMER, SIMULATED_LABEL])
def test_approval_refused_without_mandatory_line(settings, synthetic_ct, removed):
    runner = CaseRunner(settings)
    state = runner.start(synthetic_ct)
    edited = state["draft_report"]["text"].replace(removed, "")

    with pytest.raises(ApprovalRejected) as rejection:
        runner.review(state["study_id"], APPROVE | {"edited_text": edited})

    assert rejection.value.missing == [removed] and removed in str(rejection.value)
    assert runner.state(state["study_id"])["status"] == "awaiting_review"
    assert not (runner.agents.case_dir(state["study_id"]) / "report.json").exists()
    # the case can still be approved once the line is back
    assert runner.review(state["study_id"], APPROVE)["status"] == "approved"


def test_dropped_flag_is_recorded(settings, synthetic_ct):
    # A threshold no mask can meet, so that the synthetic case carries a flag
    strict = settings.verifier.model_copy(update={"min_box_iou": 1.01})
    runner = CaseRunner(settings.model_copy(update={"verifier": strict}))
    state = runner.start(synthetic_ct)
    flags = state["uncertainty_flags"]
    edited = state["draft_report"]["text"].replace(flags[0]["message"], "")
    state = runner.review(state["study_id"], APPROVE | {"edited_text": edited})
    assert state["status"] == "approved"
    assert flags and state["review"]["missing_flags"] == flags


def test_nodule_count_is_unknown_without_segmentation(settings, tmp_path):
    path = tmp_path / "real.nii.gz"
    sitk.WriteImage(sitk.Image(32, 32, 16, sitk.sitkInt16) - 800, str(path))
    state = CaseRunner(settings).start(path)
    assert report_context(state)["summary"]["nodule_count"] is None


@pytest.mark.parametrize("text", ["", "  \n "])
def test_empty_report_cannot_be_approved(settings, synthetic_ct, text):
    runner = CaseRunner(settings)
    study_id = runner.start(synthetic_ct)["study_id"]
    with pytest.raises(ApprovalRejected, match="đang trống"):
        runner.review(study_id, APPROVE | {"edited_text": text})
    assert runner.state(study_id)["status"] == "awaiting_review"


def test_short_dash_and_thousands_separator_on_review(settings, synthetic_ct):
    runner = CaseRunner(settings)
    state = runner.start(synthetic_ct)
    assert state["verifier_warnings"] == []
    edited = state["draft_report"]["text"].replace("\u2013", "-") + "\nThể tích 1.406,2 mm³."

    state = runner.review(state["study_id"], APPROVE | {"edited_text": edited})

    assert state["status"] == "approved"  # a warning, not a refusal
    assert state["review"]["thousands_separated"] == ["1.406,2"]
    assert "hàng nghìn: 1.406,2" in status_text(state)


def test_synthetic_case_with_fibrosis_has_no_stub_result(settings, synthetic_ct):
    truth_path = synthetic_ct.parent / "truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) | {"has_fibrosis": True}
    truth_path.write_text(json.dumps(truth), encoding="utf-8")

    state = CaseRunner(settings).start(synthetic_ct)

    fibrosis = state["model_outputs"]["segment_fibrosis_vfm"]
    assert fibrosis["status"] == "model_unavailable"
    assert fibrosis["fibrosis_percent"] is None and fibrosis["mask_path"] is None
    assert "has fibrosis" in fibrosis["warnings"][0]
    assert "mô hình xơ phổi chưa sẵn sàng" in state["draft_report"]["text"]


def test_guideline_citations_come_from_the_search_result(settings, synthetic_ct, monkeypatch):
    from lungvfm import schemas, tools
    from lungvfm.agents.report import check_numbers

    def fake_search(inp):
        hits = [
            schemas.GuidelineHit(
                document="Doc A", version="1", section="Sec 1", page=3, page_end=3,
                text="x", citation="[Doc A, mục Sec 1, trang 3]",
            )
        ]  # fmt: skip
        return schemas.GuidelineResult(
            study_id=inp.study_id,
            model=schemas.ModelInfo(name="hybrid-rag", version="test"),
            status="ok",
            hits=hits,
        )

    entry = tools.TOOL_REGISTRY["search_guidelines"]
    monkeypatch.setitem(
        tools.TOOL_REGISTRY, "search_guidelines", entry._replace(function=fake_search)
    )

    runner = CaseRunner(settings)
    state = runner.start(synthetic_ct)

    # the page number 3 is in the report only through the citation: it is not a stray number
    assert state["critic_issues"] == []
    assert "{guideline_1.citation}" in state["draft_report"]["template"]
    assert "[Doc A, mục Sec 1, trang 3]" in state["draft_report"]["text"]
    assert check_numbers(state["draft_report"]["template"], report_context(state)) == []
    assert runner.review(state["study_id"], APPROVE)["status"] == "approved"

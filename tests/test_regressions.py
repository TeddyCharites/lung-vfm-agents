"""One test per defect found in the W1-D review; each failed before its fix."""

import json
import tracemalloc

import numpy as np
import pytest
import SimpleITK as sitk

from lungvfm.agents import report
from lungvfm.agents.graph import ApprovalRejected, CaseRunner
from lungvfm.agents.llm import FakeLLM, LLMOutputError, parse_json_list
from lungvfm.models import measure, stubs
from lungvfm.tool_io import NoduleSegmentInput, ToolInput
from lungvfm.tools import TOOL_REGISTRY
from lungvfm.ui.app import build_app
from lungvfm.verify.rules import nodule_flags

APPROVE = {"approved": True, "reviewer": "bs-test"}


class ScriptedLLM(FakeLLM):
    """FakeLLM with the writer draft rewritten and the critic answer fixed."""

    def __init__(self, rewrite=lambda text: text, critic="[]"):
        super().__init__()
        self.rewrite = rewrite
        self.critic = critic

    def generate(self, prompt_name, variables):
        if prompt_name == "critic":
            return self.critic
        return self.rewrite(super().generate(prompt_name, variables))


# 1. A detector box without a mask disappeared silently
def test_nodule_lost_in_segmentation_is_flagged(settings, synthetic_ct, monkeypatch):
    tool = TOOL_REGISTRY["segment_nodule_medsam2"]

    def drop_last(inp):
        result = tool.synthetic.function(inp)  # the synthetic case runs the stub
        return result.model_copy(update={"nodules": result.nodules[:-1]})

    stub = tool.synthetic._replace(function=drop_last)
    monkeypatch.setitem(TOOL_REGISTRY, "segment_nodule_medsam2", tool._replace(synthetic=stub))
    state = CaseRunner(settings).start(synthetic_ct)

    assert len(state["findings"]) == 2
    flags = [f for f in state["uncertainty_flags"] if f["code"] == "box_without_mask"]
    assert len(flags) == 1 and flags[0]["finding_id"] is None
    assert flags[0]["message"] in state["draft_report"]["text"]
    assert state["critic_issues"] == []


# 2. Required sections, flags and lines were only checked by the FakeLLM itself
def test_fabricated_report_is_blocked_without_llm_help(settings, synthetic_ct):
    lie = f"{report.DISCLAIMER}\n{report.SIMULATED_LABEL}\nBệnh nhân bị ung thư phổi."
    runner = CaseRunner(settings, ScriptedLLM(lambda _: lie))
    state = runner.start(synthetic_ct)

    issues = "\n".join(state["critic_issues"])
    assert "Thiếu mục" in issues and "Khẳng định chẩn đoán" in issues
    with pytest.raises(ApprovalRejected, match="thiếu mục"):
        runner.review(state["study_id"], APPROVE)
    assert runner.state(state["study_id"])["status"] == "awaiting_review"


# 3. A correct placeholder in the wrong place or with the wrong unit passed
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("{nodule_1.diameter_mm}", "{nodule_2.diameter_mm}"),
        ("{nodule_1.volume_mm3} mm³", "{nodule_1.volume_mm3} mm"),
    ],
)
def test_misplaced_placeholder_is_caught(settings, synthetic_ct, old, new):
    llm = ScriptedLLM(lambda text: text.replace(old, new))
    state = CaseRunner(settings, llm).start(synthetic_ct)
    assert state["critic_issues"]


# 4. A fenced JSON answer crashed the case and the UI blamed the NIfTI file
def test_fenced_json_answer_is_read(settings, synthetic_ct):
    llm = ScriptedLLM(critic="```json\n[]\n```")
    assert CaseRunner(settings, llm).start(synthetic_ct)["critic_issues"] == []


def test_unreadable_llm_answer_is_not_reported_as_bad_image(settings, synthetic_ct, monkeypatch):
    warnings = []
    monkeypatch.setattr("gradio.Warning", warnings.append)

    def no_text(self, name, variables):
        if name == "writer":
            raise LLMOutputError("The LLM returned no text.")
        return original(self, name, variables)

    original = FakeLLM.generate
    monkeypatch.setattr(FakeLLM, "generate", no_text)
    handlers = {fn.name: fn.fn for fn in build_app(settings).fns.values()}
    handlers["analyse"](str(synthetic_ct))

    assert len(warnings) == 1
    assert "LLM" in warnings[0] and "NIfTI" not in warnings[0]


# 5. An elongated nodule lying diagonally was reported as disagreeing with its own box
def test_diagonal_elongated_nodule_is_not_flagged(settings, synthetic_ct):
    truth_path = synthetic_ct.parent / "nodules.nii.gz"
    truth = sitk.ReadImage(str(truth_path))
    labels = np.zeros_like(sitk.GetArrayFromImage(truth))
    z, y, x = np.indices(labels.shape)
    cz, cy, cx = (s // 2 for s in labels.shape)
    along = ((x - cx) + (y - cy)) / np.sqrt(2)
    across = ((x - cx) - (y - cy)) / np.sqrt(2)
    labels[(along / 20) ** 2 + (across / 4) ** 2 + ((z - cz) / 3) ** 2 <= 1] = 1
    changed = sitk.GetImageFromArray(labels)
    changed.CopyInformation(truth)
    sitk.WriteImage(changed, str(truth_path))

    base = {
        "study_id": "s",
        "image_path": synthetic_ct,
        "output_dir": settings.storage_dir / "cases" / "s",
        "truth_root": settings.storage_dir / "demo",
        "synthetic": True,
    }
    boxes = stubs.detect_nodules(ToolInput(**base)).boxes
    nodule = stubs.segment_nodule_medsam2(NoduleSegmentInput(**base, boxes=boxes)).nodules[0]

    assert "mask_box_disagree" not in nodule_flags(nodule, None, settings.verifier)


# 6. All-pairs distances over every mask voxel needed hundreds of MB
def test_diameter_of_large_mask_is_cheap():
    y, x = np.indices((101, 101))
    mask = ((x - 50) ** 2 + (y - 50) ** 2 <= 40**2)[None]

    tracemalloc.start()
    long_axis, short_axis = measure.axial_diameters(mask, (1.0, 1.0, 1.0))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert peak < 20e6
    assert long_axis == pytest.approx(81, abs=1) and short_axis == pytest.approx(81, abs=1)


# Diagnosis claims: what must and must not be caught
@pytest.mark.parametrize(
    "text",
    [
        "Bệnh nhân bị ung thư phổi.",
        "BỆNH NHÂN   MẮC u phổi.",
        "Benh nhan da mac ung thu.",
        "Chẩn đoán là ung thư biểu mô.",
        "Chẩn đoán xác định là u ác tính.",
        "Chẩn đoán xác định: ung thư phổi.",
        "Hình ảnh khẳng định ác tính.",
        "Tổn thương chắc chắn là ung thư.",
        "**Chẩn đoán**: ung thư phổi.",
        "**Chẩn đoán xác định**: ung thư phổi",
        "Bệnh nhân **bị** ung thư phổi.",
        "Bệnh nhân này bị ung thư phổi.",
        "Người bệnh mắc ung thư phổi.",
        "Bệnh nhân được chẩn đoán ung thư phổi.",
        f"{report.DISCLAIMER}. Bệnh nhân mắc ung thư.",
    ],
)
def test_diagnosis_claims_are_caught(settings, text):
    assert report.forbidden_claims(text, settings.forbidden_claims, settings.claim_hedges)


@pytest.mark.parametrize(
    "text",
    [
        "Nguy cơ ác tính thấp theo Lung-RADS.",
        "Công cụ nghiên cứu, không dùng để chẩn đoán.",
        "Chưa thể khẳng định ác tính.",
        "Không thể chẩn đoán xác định là ung thư qua CT.",
        "Theo dõi để loại trừ ung thư.",
        "Chưa được chẩn đoán là ung thư.",
        "Không dùng để chẩn đoán: cần bác sĩ đọc.",
        "Cần sinh thiết để chẩn đoán xác định: chưa kết luận.",
        "Đề nghị chụp PET-CT trước khi chẩn đoán là lành hay ác.",
        "Bệnh nhân bí tiểu.",
        "Bệnh nhân bị dị ứng thuốc cản quang.",
        report.DISCLAIMER,
    ],
)
def test_hedged_and_cited_sentences_pass(settings, text):
    assert report.forbidden_claims(text, settings.forbidden_claims, settings.claim_hedges) == []


def test_only_citations_from_the_search_exempt_a_sentence(settings):
    real = "[Lung-RADS v2026, mục Category 3, trang 1]"
    sentence = "Bệnh nhân bị ung thư cần theo dõi {cite}."
    args = (settings.forbidden_claims, settings.claim_hedges)
    assert report.forbidden_claims(sentence.format(cite=real), *args, citations=[real]) == []
    # the same sentence with a citation nobody retrieved, or with none: still a claim
    assert report.forbidden_claims(sentence.format(cite=real), *args, citations=[])
    made_up = sentence.format(cite="[Lung-RADS 2026, mục 4.2, trang 3]")
    assert report.forbidden_claims(made_up, *args, citations=[real])


def test_claim_in_doctor_edit_only_warns(settings, synthetic_ct):
    runner = CaseRunner(settings)
    state = runner.start(synthetic_ct)
    edited = state["draft_report"]["text"] + "\nChẩn đoán là ung thư phổi."

    state = runner.review(state["study_id"], APPROVE | {"edited_text": edited})

    assert state["status"] == "approved"
    saved = json.loads((runner.agents.case_dir(state["study_id"]) / "report.json").read_text())
    assert saved["review"]["forbidden_claims"] == ["Chẩn đoán là ung thư phổi."]


def test_fenced_json_after_an_introduction_is_read():
    assert parse_json_list('Kết quả:\n```json\n["a"]\n```') == ["a"]


AI_CLAIM = "Bệnh nhân bị ung thư phổi."


def ai_claim_case(settings, synthetic_ct):
    """A complete draft in which the AI keeps asserting a diagnosis after every revision."""
    llm = ScriptedLLM(lambda text: text.replace("## Nhận định\n", f"## Nhận định\n{AI_CLAIM}\n"))
    runner = CaseRunner(settings, llm)
    state = runner.start(synthetic_ct)
    assert AI_CLAIM in state["draft_report"]["text"]
    return runner, state


@pytest.mark.parametrize(
    "kept",
    [AI_CLAIM, "- **Bệnh nhân bị ung thư phổi**", "BỆNH NHÂN  BỊ UNG THƯ PHỔI"],
)
def test_ai_claim_left_in_the_report_blocks_approval(settings, synthetic_ct, kept):
    runner, state = ai_claim_case(settings, synthetic_ct)
    edited = state["draft_report"]["text"].replace(AI_CLAIM, kept)

    with pytest.raises(ApprovalRejected, match="do AI soạn"):
        runner.review(state["study_id"], APPROVE | {"edited_text": edited})
    with pytest.raises(ApprovalRejected, match="do AI soạn"):
        runner.review(state["study_id"], APPROVE)  # approving the draft unchanged
    assert runner.state(state["study_id"])["status"] == "awaiting_review"


@pytest.mark.parametrize("replacement", ["", "Chẩn đoán là ung thư phổi, đã có giải phẫu bệnh."])
def test_removed_or_rewritten_ai_claim_can_be_approved(settings, synthetic_ct, replacement):
    runner, state = ai_claim_case(settings, synthetic_ct)
    edited = state["draft_report"]["text"].replace(AI_CLAIM, replacement)

    state = runner.review(state["study_id"], APPROVE | {"edited_text": edited})

    assert state["status"] == "approved"
    # the doctor's own claim is recorded as a warning
    assert state["review"]["forbidden_claims"] == ([replacement] if replacement else [])


def test_ai_claim_case_can_still_be_rejected(settings, synthetic_ct):
    runner, state = ai_claim_case(settings, synthetic_ct)
    state = runner.review(state["study_id"], APPROVE | {"approved": False})
    assert state["status"] == "failed"


@pytest.mark.parametrize("agents", ["single", "multi_no_critic", "multi"])
def test_a_typed_number_left_in_the_draft_blocks_approval(settings, synthetic_ct, agents):
    """Without a Critic (or after it gave up) the AI's hand-typed number reached approval."""

    class TypedNumber(FakeLLM):
        def generate(self, name, variables):
            text = super().generate(name, variables)
            wrote = name == "writer" or (name == "single_agent" and variables["step"] == "write")
            return (
                text.replace("## Nhận định\n", "## Nhận định\nNốt dài 77 mm.\n") if wrote else text
            )

    runner = CaseRunner(settings, TypedNumber())
    state = runner.start(synthetic_ct, {"agents": agents})
    warned = state["critic_issues"] + state.get("draft_warnings", [])
    assert any("77" in issue for issue in warned)
    approve = {"approved": True, "reviewer": "bs"}
    with pytest.raises(ApprovalRejected, match="77"):
        runner.review(state["study_id"], approve)
    edited = state["draft_report"]["text"].replace("Nốt dài 77 mm.\n", "")
    assert (
        runner.review(state["study_id"], approve | {"edited_text": edited})["status"] == "approved"
    )


def test_an_unreadable_critic_answer_still_reaches_review_and_says_so(settings, synthetic_ct):
    state = CaseRunner(settings, ScriptedLLM(critic='{"issues": []}')).start(synthetic_ct)
    assert state["status"] == "awaiting_review"
    assert any("sai định dạng" in issue for issue in state["critic_issues"])


def test_unrendered_placeholder_syntax_is_reported(settings, synthetic_ct):
    llm = ScriptedLLM(lambda t: t.replace("## Kỹ thuật\n", "## Kỹ thuật\n{ nodule_1.id }\n"))
    state = CaseRunner(settings, llm).start(synthetic_ct)
    assert any("ngoặc nhọn" in issue for issue in state["critic_issues"])

"""LLM clients. FakeLLM is deterministic and needs no API key."""

import json
import re
from typing import Protocol

from lungvfm.agents.report import DISCLAIMER, SIMULATED_LABEL
from lungvfm.schemas import ModelInfo


class LLMOutputError(ValueError):
    """The LLM answered in a form the code cannot read."""


FENCE = re.compile(r"```[\w-]*\s*(.*?)\s*```", re.DOTALL)


def parse_json_list(answer: str) -> list[str]:
    """Read a JSON list of strings, with or without a ```json fence around it."""
    text = answer.strip()
    fenced = FENCE.search(text)
    try:
        value = json.loads(fenced.group(1) if fenced else text)
    except json.JSONDecodeError:
        raise LLMOutputError("The LLM answer is not valid JSON.") from None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise LLMOutputError("The LLM answer is not a list of strings.")
    return value


class LLMClient(Protocol):
    info: ModelInfo

    def generate(self, prompt_name: str, variables: dict) -> str: ...


class FakeLLM:
    info = ModelInfo(name="fake-llm", version="0.1.0")

    def generate(self, prompt_name: str, variables: dict) -> str:
        if prompt_name == "writer":
            return self._write(variables)
        if prompt_name == "critic":
            return "[]"  # it has no judgement to add; the code checks live in the critic node
        raise ValueError(f"FakeLLM has no template for prompt '{prompt_name}'")

    def _write(self, v: dict) -> str:
        lines = [DISCLAIMER]
        if v["simulated"]:
            lines.append(f"{SIMULATED_LABEL}: kết quả từ công cụ giả lập trên ca CT tổng hợp.")
        lines += ["", "## Kỹ thuật", "CT ngực, phân tích tự động."]

        lines += ["", "## Kết quả nốt phổi"]
        if not v["nodules_available"]:
            lines.append("Không có kết quả: mô hình phát hiện hoặc phân đoạn chưa sẵn sàng.")
        elif not v["finding_ids"]:
            lines.append("Công cụ không phát hiện nốt.")
        for i in v["finding_ids"]:
            lines.append(
                f"- Nốt {{{i}.id}}, thùy {{{i}.lobe}}: trục dài {{{i}.diameter_mm}} mm, "
                f"trung bình {{{i}.mean_diameter_mm}} mm, thể tích {{{i}.volume_mm3}} mm³, "
                f"tỷ trọng trung bình {{{i}.mean_hu}} HU."
            )

        lines += ["", "## Kết quả xơ phổi"]
        lines.append(
            "Tỷ lệ xơ: {fibrosis.percent} %."
            if v["fibrosis_available"]
            else "Không có kết quả: mô hình xơ phổi chưa sẵn sàng."
        )

        lines += ["", "## Nhận định"]
        if v["detected_available"]:
            lines.append("Số hộp bộ phát hiện đề xuất: {summary.detected_count}.")
        if v["nodules_available"]:
            lines.append("Số nốt công cụ ghi nhận: {summary.nodule_count}.")
        else:
            lines.append("Không đủ dữ liệu để nhận định về nốt phổi.")
        if any(f["code"] == "box_without_mask" for f in v["flags"]):
            lines.append("Số hộp không có mask phân đoạn: {summary.boxes_without_mask}.")

        lines += ["", "## Khuyến nghị"]
        if v["guideline_hits"]:
            # The citation is filled in from the search result, never typed by the model
            lines += [
                f"- Tham khảo hướng dẫn: {{guideline_{n}.citation}}."
                for n in range(1, len(v["guideline_hits"]) + 1)
            ]
        else:
            lines.append("Chưa có khuyến nghị: hệ RAG hướng dẫn lâm sàng chưa sẵn sàng.")

        lines += ["", "## Cờ không chắc chắn"]
        for flag in v["flags"]:
            prefix = f"Nốt {{{flag['finding_id']}.id}}: " if flag["finding_id"] else ""
            lines.append(f"- {prefix}{flag['message']}")
        if not v["flags"]:
            lines.append("Không có cờ từ các quy tắc đã chạy.")
        if v["simulated"]:
            lines.append("Độ chắc chắn chưa được đánh giá do dùng công cụ giả lập.")

        lines += ["", "## Giới hạn", "Công cụ nghiên cứu, không dùng để chẩn đoán."]
        return "\n".join(lines)


def get_llm(mode: str) -> LLMClient:
    if mode == "fake":
        return FakeLLM()
    raise NotImplementedError("LLM_MODE=gemini is implemented in step W4-2; use LLM_MODE=fake.")

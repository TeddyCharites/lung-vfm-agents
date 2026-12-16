"""LLM clients. FakeLLM is deterministic and needs no API key."""

import json
from typing import Protocol

from lungvfm.agents.report import DISCLAIMER, SIMULATED_LABEL, check_required
from lungvfm.schemas import ModelInfo


class LLMClient(Protocol):
    info: ModelInfo

    def generate(self, prompt_name: str, variables: dict) -> str: ...


class FakeLLM:
    info = ModelInfo(name="fake-llm", version="0.1.0")

    def generate(self, prompt_name: str, variables: dict) -> str:
        if prompt_name == "writer":
            return self._write(variables)
        if prompt_name == "critic":
            issues = check_required(variables["report"], variables["flags"], variables["simulated"])
            return json.dumps(issues, ensure_ascii=False)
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
        if v["nodules_available"]:
            lines.append("Số nốt công cụ ghi nhận: {summary.nodule_count}.")
        else:
            lines.append("Không đủ dữ liệu để nhận định về nốt phổi.")

        lines += ["", "## Khuyến nghị"]
        if v["guideline_hits"]:
            lines += [f"- Xem {h['document']}, mục {h['section']}." for h in v["guideline_hits"]]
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

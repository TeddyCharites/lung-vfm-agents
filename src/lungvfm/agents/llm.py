"""LLM clients. FakeLLM is deterministic and needs no API key; GeminiLLM sends JSON text only.

Every call is recorded in `traces` (agent, tokens, seconds, error type); CaseRunner stores them in
the agent_traces table. Nothing of the request or answer is logged.
"""

import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import httpx

from lungvfm.agents.report import DISCLAIMER, SIMULATED_LABEL
from lungvfm.config import LlmSettings, Settings
from lungvfm.schemas import ModelInfo

logger = logging.getLogger(__name__)
PROMPTS_DIR = Path(__file__).parent / "prompts"
# Prompts whose answer must be a JSON list of strings
JSON_PROMPTS = ("critic", "vision_orchestrator")
RETRY_CODES = (429, 500, 502, 503, 504)
# What google-genai raises on a timeout or a network failure (not subclasses of TimeoutError)
NETWORK_ERRORS = (TimeoutError, httpx.TimeoutException, httpx.ConnectError)


class LLMOutputError(ValueError):
    """The LLM answered in a form the code cannot read."""


class LLMQuotaError(RuntimeError):
    """The API keeps refusing for rate or quota, or the call budget is spent."""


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


def strip_fence(answer: str) -> str:
    """A whole answer wrapped in a code fence, without the fence."""
    text = answer.strip()
    fenced = FENCE.fullmatch(text)
    return fenced.group(1) if fenced else text


def load_prompt(name: str, folder: Path = PROMPTS_DIR) -> tuple[str, str]:
    """(instruction text, version) of agents/prompts/<name>.md."""
    raw = (folder / f"{name}.md").read_text(encoding="utf-8")
    _, header, body = raw.split("---", 2)
    version = re.search(r"version:\s*([\w.]+)", header)
    return body.strip(), version.group(1) if version else "unversioned"


class LLMClient(Protocol):
    info: ModelInfo
    traces: list[dict]

    def generate(self, prompt_name: str, variables: dict) -> str: ...


class FakeLLM:
    info = ModelInfo(name="fake-llm", version="0.1.0")

    def __init__(self):
        self.traces: list[dict] = []

    def generate(self, prompt_name: str, variables: dict) -> str:
        self.traces.append({"agent": prompt_name, "tokens_in": 0, "tokens_out": 0,
                            "seconds": 0.0, "error": None})  # fmt: skip
        if prompt_name == "writer":
            return self._write(variables)
        if prompt_name == "critic":
            return "[]"  # it has no judgement to add; the code checks live in the critic node
        if prompt_name == "vision_orchestrator":
            return json.dumps(variables["available_branches"])
        if prompt_name == "qa":
            return self._answer(variables)
        if prompt_name == "single_agent":
            if variables["step"] == "plan":
                return json.dumps(list(variables["tools"]))
            return self._write(variables)
        raise ValueError(f"FakeLLM has no template for prompt '{prompt_name}'")

    def _answer(self, v: dict) -> str:
        if not v["finding_ids"]:
            return "Kết quả đã lưu không có nốt nào."
        return "\n".join(
            f"Nốt {{{i}.id}}: trục dài {{{i}.diameter_mm}} mm, thùy {{{i}.lobe}}."
            for i in v["finding_ids"]
        )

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


class GeminiLLM:
    """Gemini through google-genai. `max_calls` is a hard budget of API requests."""

    def __init__(
        self,
        api_key: str,
        settings: LlmSettings,
        max_calls: int | None = None,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(settings.timeout_s * 1000)),
            )
        self.client = client
        self.settings = settings
        self.max_calls = max_calls
        self.calls = 0  # requests sent, retries included
        self.traces: list[dict] = []
        self.info = ModelInfo(name=settings.model, version="unknown")
        self._sleep = sleep
        self._last = 0.0

    def generate(self, prompt_name: str, variables: dict) -> str:
        instruction, version = load_prompt(prompt_name)
        content = json.dumps(variables, ensure_ascii=False)  # raises for anything but JSON data
        config = {"system_instruction": instruction, "temperature": 0}
        if prompt_name in JSON_PROMPTS or variables.get("step") == "plan":
            config["response_mime_type"] = "application/json"
        started = time.perf_counter()
        trace = {"agent": prompt_name, "prompt_version": version, "tokens_in": 0,
                 "tokens_out": 0, "seconds": 0.0, "error": None}  # fmt: skip
        self.traces.append(trace)
        try:
            response = self._send(content, config)
        except Exception as error:
            trace["error"] = type(error).__name__
            raise
        finally:
            trace["seconds"] = round(time.perf_counter() - started, 3)
        usage = getattr(response, "usage_metadata", None)
        trace["tokens_in"] = getattr(usage, "prompt_token_count", 0) or 0
        trace["tokens_out"] = getattr(usage, "candidates_token_count", 0) or 0
        self.info = ModelInfo(
            name=self.settings.model,
            version=getattr(response, "model_version", None) or "unknown",
        )
        if not response.text:
            raise LLMOutputError("The LLM returned no text.")
        return strip_fence(response.text)

    def _send(self, content: str, config: dict):
        for attempt in range(self.settings.max_retries + 1):
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise LLMQuotaError("The call budget is spent.")
            wait = self.settings.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self.calls += 1
            self._last = time.monotonic()
            try:
                return self.client.models.generate_content(
                    model=self.settings.model, contents=content, config=config
                )
            except Exception as error:  # the message may quote the request: keep only the code
                code = getattr(error, "code", None)
                logger.warning("Gemini call failed: %s %s", type(error).__name__, code)
                if code not in RETRY_CODES and not isinstance(error, NETWORK_ERRORS):
                    raise
                if attempt == self.settings.max_retries:
                    if code == 429:
                        raise LLMQuotaError("Rate or quota limit reached.") from None
                    raise
                self._sleep(min(10 * 2**attempt, 60))
        raise AssertionError("unreachable")


def get_llm(settings: Settings) -> LLMClient:
    if settings.llm_mode == "fake":
        return FakeLLM()
    if settings.gemini_api_key is None:
        raise ValueError("LLM_MODE=gemini needs GEMINI_API_KEY in .env.")
    return GeminiLLM(settings.gemini_api_key.get_secret_value(), settings.llm)

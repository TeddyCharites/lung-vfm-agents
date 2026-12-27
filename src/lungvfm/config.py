"""Load settings. Precedence: environment variables > .env > configs/default.yaml."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
CRITIC_RULES = REPO_ROOT / "configs" / "critic_rules.yaml"
MNT_ROOT = Path("/mnt")
DEVICE_PATTERN = re.compile(r"auto|cpu|cuda(:\d+)?")


class VerifierThresholds(BaseModel):
    """Verifier rule thresholds (design.md table 4.2). Not yet tuned on validation data."""

    min_box_iou: float = 0.50
    outside_box_fraction: float = 0.30
    min_hu_box_fill: float = 0.20
    max_hu_elongation: float = 2.5
    max_hu_outside_fraction: float = 0.50


class DetectorSettings(BaseModel):
    """RetinaNet. The threshold is a placeholder, to be tuned on LIDC validation, not LUNA16."""

    score_threshold: float = Field(default=0.5, ge=0, le=1)


class RagSettings(BaseModel):
    """Guideline retrieval (design.md 4.5). Chunking is fixed in rag/ingest.py."""

    top_k: int = Field(default=4, ge=1, le=5)  # the design keeps 3 to 5 passages
    rerank: bool = True
    candidates: int = Field(default=20, ge=5)  # RRF list handed to the reranker
    device: str = "cpu"  # keep the GPU free for the 3D models


class LlmSettings(BaseModel):
    """Gemini call settings (LLM_MODE=gemini). Only JSON text is ever sent, never images."""

    model: str = "gemini-3.5-flash"  # the version really used is recorded in every report
    timeout_s: float = Field(default=60, gt=0)
    max_retries: int = Field(default=3, ge=0)
    min_interval_s: float = Field(default=6.0, ge=0)  # free-tier rate limit
    # The guideline PDFs are copyrighted: their text is not sent to the API unless switched on.
    # The Writer then only cites the passages found, without paraphrasing them.
    send_guideline_text: bool = False


class Settings(BaseModel):
    data_dir: Path
    storage_dir: Path
    device: str
    demo_mode: bool
    allow_mnt_paths: bool = False
    llm_mode: Literal["fake", "gemini"] = "fake"
    synthetic_seed: int = 0
    verifier: VerifierThresholds = VerifierThresholds()
    detector: DetectorSettings = DetectorSettings()
    rag: RagSettings = RagSettings()
    llm: LlmSettings = LlmSettings()
    # Regexes from configs/critic_rules.yaml; an empty list would switch the rule off
    forbidden_claims: list[str] = Field(min_length=1)
    claim_hedges: list[str]
    gemini_api_key: SecretStr | None = None
    case_id_salt: SecretStr | None = None  # salt for hashing case ids; required to preprocess
    gradio_user: str | None = None
    gradio_password: SecretStr | None = None


def resolve_device(device: str) -> str:
    """Validate the device and turn "auto" into "cuda" or "cpu"."""
    if not DEVICE_PATTERN.fullmatch(device):
        raise ValueError(f"Invalid DEVICE {device!r}: use auto, cpu, cuda or cuda:N.")
    if device != "auto":
        return device
    import torch  # imported lazily: it is slow to load

    return "cuda" if torch.cuda.is_available() else "cpu"


def check_data_path(name: str, path: Path, allow_mnt: bool) -> None:
    """Reject relative paths and, unless allowed, paths on Windows drives (/mnt/*)."""
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path or start with ~, got '{path}'.")
    # resolve() also catches symlinks and ".." that lead into /mnt
    if not allow_mnt and path.resolve().is_relative_to(MNT_ROOT):
        raise ValueError(
            f"{name}='{path}' is under /mnt/, which is slow from WSL. "
            "Use a path inside WSL, or set ALLOW_MNT_PATHS=1 if you really need it."
        )


def load_settings(
    config_path: Path = DEFAULT_CONFIG,
    env_file: Path | None = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Build settings. Empty environment values are ignored."""
    values = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    rules = yaml.safe_load(CRITIC_RULES.read_text(encoding="utf-8"))
    values |= {name: rules[name] for name in ("forbidden_claims", "claim_hedges")}
    dotenv = dotenv_values(env_file) if env_file is not None else {}
    environ = os.environ if environ is None else environ

    for source in (dotenv, environ):
        for name in Settings.model_fields:
            if name in (
                "verifier",
                "detector",
                "rag",
                "llm",
                "forbidden_claims",
                "claim_hedges",
            ):  # YAML only
                continue
            value = source.get(name.upper())
            if value:
                values[name] = value

    values["device"] = resolve_device(values["device"])
    for name in ("data_dir", "storage_dir"):
        values[name] = Path(values[name]).expanduser()
    settings = Settings(**values)  # parses booleans such as ALLOW_MNT_PATHS=0
    for name in ("data_dir", "storage_dir"):
        check_data_path(name.upper(), getattr(settings, name), settings.allow_mnt_paths)
    return settings

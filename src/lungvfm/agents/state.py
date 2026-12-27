"""Shared graph state (design.md 4.3). Values are JSON-serialisable."""

from typing import Literal, TypedDict


class CaseState(TypedDict, total=False):
    study_id: str
    task: Literal["full_read", "qa", "experiment"]
    run_config: dict
    preprocess: dict | None
    screening: dict | None
    model_outputs: dict
    findings: list[dict]
    uncertainty_flags: list[dict]
    guideline_hits: list[dict]
    draft_report: dict | None
    critic_issues: list[str]
    draft_warnings: list[str]  # code checks of a run without Critic; shown, not a detection
    verifier_warnings: list[str]
    revision_count: int
    review: dict | None
    question: str | None  # qa only
    answer: str | None  # qa only
    status: Literal["processing", "awaiting_review", "approved", "failed"]

"""The persistent runner used by the API and the UI: state and records survive a restart."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from lungvfm.agents.graph import CaseRunner
from lungvfm.agents.llm import LLMClient
from lungvfm.config import Settings
from lungvfm.db import Database


def persistent_runner(settings: Settings, llm: LLMClient | None = None) -> CaseRunner:
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.storage_dir / "checkpoints.db", check_same_thread=False)
    config = settings.model_dump(include={"verifier", "detector", "rag", "llm", "llm_mode"})
    database = Database(settings.storage_dir / "lungvfm.db", config)
    return CaseRunner(settings, llm, checkpointer=SqliteSaver(connection), database=database)

"""SQLite tables of design.md table 4.4. Pseudonymous ids only; no patient data."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import ForeignKey, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Base(DeclarativeBase):
    pass


class Study(Base):
    __tablename__ = "studies"
    study_id: Mapped[str] = mapped_column(primary_key=True)
    source: Mapped[str]  # "synthetic" or "upload"
    spacing: Mapped[str]
    status: Mapped[str]
    created_at: Mapped[str]


class ModelRun(Base):
    __tablename__ = "model_runs"
    run_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id"), index=True)
    tool: Mapped[str]
    model_name: Mapped[str]
    model_version: Mapped[str]
    config_hash: Mapped[str]
    runtime_s: Mapped[float | None]
    peak_vram_mb: Mapped[float | None]
    status: Mapped[str]
    created_at: Mapped[str]


class FindingRow(Base):
    __tablename__ = "findings"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id"), index=True)
    finding_id: Mapped[str]
    kind: Mapped[str]
    values: Mapped[str]  # JSON of the tool measurements
    run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.run_id"))


class Agreement(Base):
    __tablename__ = "agreements"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id"), index=True)
    pair: Mapped[str]
    value: Mapped[float | None]
    flag: Mapped[str | None]


class Report(Base):
    __tablename__ = "reports"
    report_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id"), index=True)
    draft: Mapped[str]
    final: Mapped[str | None]
    status: Mapped[str]
    reviewer: Mapped[str | None]
    created_at: Mapped[str]


class AgentTrace(Base):
    __tablename__ = "agent_traces"
    trace_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(index=True)
    agent: Mapped[str]
    tool: Mapped[str | None]
    tokens_in: Mapped[int]
    tokens_out: Mapped[int]
    seconds: Mapped[float]
    error: Mapped[str | None]
    created_at: Mapped[str]


class Database:
    def __init__(self, path: Path, config: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}")
        Base.metadata.create_all(self.engine)
        text = json.dumps(config, sort_keys=True, default=str)
        self.config_hash = hashlib.sha256(text.encode()).hexdigest()[:12]

    def add_study(self, study_id: str, synthetic: bool, spacing) -> None:
        with Session(self.engine) as session, session.begin():
            session.merge(
                Study(
                    study_id=study_id,
                    source="synthetic" if synthetic else "upload",
                    spacing=json.dumps([round(float(s), 4) for s in spacing]),
                    status="registered",
                    created_at=now(),
                )
            )

    def add_traces(self, study_id: str, traces: list[dict]) -> None:
        with Session(self.engine) as session, session.begin():
            self._traces(session, study_id, traces)

    def _traces(self, session: Session, study_id: str, traces: list[dict]) -> None:
        for t in traces:
            session.add(
                AgentTrace(
                    study_id=study_id,
                    agent=t["agent"],
                    tool=None,
                    tokens_in=t["tokens_in"],
                    tokens_out=t["tokens_out"],
                    seconds=t["seconds"],
                    error=t["error"],
                    created_at=now(),
                )  # fmt: skip
            )

    def record_run(self, state: dict, traces: list[dict]) -> None:
        study_id = state["study_id"]
        with Session(self.engine) as session, session.begin():
            runs = {}
            for tool, out in state["model_outputs"].items():
                run = ModelRun(
                    study_id=study_id, tool=tool, model_name=out["model"]["name"],
                    model_version=out["model"]["version"], config_hash=self.config_hash,
                    runtime_s=out.get("runtime_s"), peak_vram_mb=out.get("peak_vram_mb"),
                    status=out["status"], created_at=now(),
                )  # fmt: skip
                session.add(run)
                session.flush()
                runs[tool] = run.run_id
            for finding in state["findings"]:
                values = finding["values"]
                session.add(
                    FindingRow(
                        study_id=study_id,
                        finding_id=finding["id"],
                        kind=finding["type"],
                        values=json.dumps(values),
                        run_id=runs["segment_nodule_medsam2"],
                    )  # fmt: skip
                )
                session.add(
                    Agreement(
                        study_id=study_id,
                        pair=f"{finding['id']}: mask/detector box IoU",
                        value=values["mask_box_iou"],
                        flag=",".join(finding["flags"]) or None,
                    )
                )
            for flag in state["uncertainty_flags"]:
                if flag["finding_id"] is None:
                    session.add(
                        Agreement(study_id=study_id, pair="case", value=None, flag=flag["code"])
                    )
            if state.get("draft_report"):
                session.add(
                    Report(
                        study_id=study_id,
                        draft=state["draft_report"]["text"],
                        final=None,
                        status=state["status"],
                        reviewer=None,
                        created_at=now(),
                    )  # fmt: skip
                )
            self._traces(session, study_id, traces)
            study = session.get(Study, study_id)
            if study:
                study.status = state["status"]

    def record_review(self, state: dict) -> None:
        study_id, review = state["study_id"], state["review"]
        with Session(self.engine) as session, session.begin():
            report = session.scalars(
                select(Report).where(Report.study_id == study_id).order_by(Report.report_id.desc())
            ).first()
            if report:
                report.final = review["final_text"]
                report.status = state["status"]
                report.reviewer = review["reviewer"]
            study = session.get(Study, study_id)
            if study:
                study.status = state["status"]

    def rows(self, table: type[Base], study_id: str) -> list:
        with Session(self.engine, expire_on_commit=False) as session:
            return list(session.scalars(select(table).where(table.study_id == study_id)))

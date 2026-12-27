"""TN5: planted errors against the agent configurations (design.md 5.7).

1. prepare: the vision models run once per case; every configuration reuses those results.
2. run: each case, configuration and variant (clean or one planted error). Resumable.
3. report.

  uv run python eval/tn5_agents.py prepare eval/e2e_cases.jsonl   # {"image": "..."} per line
  uv run python eval/tn5_agents.py run                            # fake LLM
  uv run python eval/tn5_agents.py run --llm gemini --max-calls 100
  uv run python eval/tn5_agents.py report

Cases must be synthetic or anonymised. Only JSON text reaches the LLM.
"""

import argparse
import csv
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from inject import ERRORS, TEXT_ERRORS, caught, drop_nodule, inject_text

from lungvfm.agents.graph import CaseRunner
from lungvfm.agents.llm import FakeLLM, LLMQuotaError, get_llm
from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.safelog import describe_error, setup_safe_logging
from lungvfm.synthetic import make_synthetic_ct

CONFIGS = ("single", "multi", "multi_no_verifier", "multi_no_critic")  # A1, AM, AM-V, AM-C
NAMES = dict(zip(CONFIGS, ("A1", "AM", "AM−V", "AM−C"), strict=True))
SEED = 0
MAX_FAILURES_IN_A_ROW = 3


class Planted:
    """The LLM of one run, with one error put into the first draft it writes."""

    def __init__(self, llm, error: str | None, rng, values: dict):
        self.llm, self.error, self.rng, self.values = llm, error, rng, values
        self.planted = None
        self.written = False

    @property
    def traces(self):
        return self.llm.traces

    @property
    def info(self):
        return self.llm.info

    def generate(self, name: str, variables: dict) -> str:
        text = self.llm.generate(name, variables)
        writes = name == "writer" or (name == "single_agent" and variables.get("step") == "write")
        if writes and not self.written:
            self.written = True
            if self.error in TEXT_ERRORS:
                found = inject_text(text, self.error, self.rng, self.values)
                if found:
                    text, self.planted = found
        return text


def run_one(settings, llm, case: Path, config: str, error: str | None, seed: int) -> dict:
    rng = random.Random(f"{seed}:{case.name}:{error}")
    outputs = json.loads((case / "precomputed.json").read_text(encoding="utf-8"))
    nodules = outputs.get("segment_nodule_medsam2", {}).get("nodules", [])
    values = {f"nodule_{n['id']}": n.get("diameter_mm") for n in nodules}
    wrapped = Planted(llm, error, rng, values)
    record = {"case": case.name, "config": config, "variant": error or "clean"}
    with tempfile.TemporaryDirectory() as temporary:
        folder = case
        if error == "dropped_nodule":
            found = drop_nodule(outputs, rng)
            if not found:
                return record | {"applicable": False}
            folder = Path(temporary) / case.name
            shutil.copytree(case, folder)
            (folder / "precomputed.json").write_text(json.dumps(found[0]), encoding="utf-8")
            wrapped.planted = found[1]
        seen = len(llm.traces)
        start = time.perf_counter()
        state = CaseRunner(settings, wrapped).start_demo(folder, {"agents": config})
    traces = llm.traces[seen:]
    if error and wrapped.planted is None:
        return record | {"applicable": False}
    issues, flags = state.get("critic_issues", []), state["uncertainty_flags"]
    record |= {
        "applicable": True,
        "seconds": round(time.perf_counter() - start, 3),
        "llm_seconds": round(sum(t["seconds"] for t in traces), 3),
        "tokens_in": sum(t["tokens_in"] for t in traces),
        "tokens_out": sum(t["tokens_out"] for t in traces),
        "llm_calls": len(traces),
        "model": llm.info.name,
        "model_version": llm.info.version,
    }
    if error:
        template = state["draft_report"]["template"]
        record["caught"] = caught(error, wrapped.planted, issues, flags, template)
    else:
        record["critic_alarm"] = bool(issues)
        record["box_alarm"] = any(f["code"] == "box_without_mask" for f in flags)
    return record


def read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_all(settings, llm, cases: list[Path], path: Path, seed: int = SEED) -> bool:
    """False if the LLM quota stopped the run. Finished combinations are skipped on restart."""
    done = {(r["case"], r["config"], r["variant"]) for r in read_records(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    broken = 0  # failures in a row: a service that is down must not eat the call budget
    for case in cases:
        for error in (None, *ERRORS):
            for config in CONFIGS:
                if (case.name, config, error or "clean") in done:
                    continue
                try:
                    record = run_one(settings, llm, case, config, error, seed)
                except LLMQuotaError as quota:
                    print(f"Stopped: {describe_error(quota)}. Run the same command to go on.")
                    return False
                except Exception as problem:  # noqa: BLE001  retried on the next start
                    print(f"{case.name} {config} {error}: failed, {describe_error(problem)}")
                    broken += 1
                    if broken >= MAX_FAILURES_IN_A_ROW:
                        print("Stopped: several runs failed in a row. Run the same command later.")
                        return False
                    continue
                broken = 0
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
    return True


def prepare(settings, list_file: Path, target: Path) -> None:
    runner = CaseRunner(settings, FakeLLM())
    lines = [line for line in list_file.read_text(encoding="utf-8").splitlines() if line]
    for number, line in enumerate(lines, start=1):
        folder = target / f"case{number:02d}"
        if folder.exists():
            continue
        state = runner.start(Path(json.loads(line)["image"]))
        runner.export_demo(state["study_id"], folder)
        print(f"{folder.name}: ready")


def quartiles(values: list[float]) -> str:
    low, mid, high = np.percentile(values, [25, 50, 75])
    return f"{mid:.2f} ({low:.2f}–{high:.2f})"


def write_report(records: list[dict], out: Path, note: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cases = len({r["case"] for r in records})
    models = sorted({f"{r['model']} {r['model_version']}" for r in records if "model" in r})
    rows = []
    for config in CONFIGS:
        mine = [r for r in records if r["config"] == config and r["applicable"]]
        row = {"config": NAMES[config]}
        for error in ERRORS:
            runs = [r for r in mine if r["variant"] == error]
            row[error] = f"{sum(r['caught'] for r in runs)}/{len(runs)}"
        clean = [r for r in mine if r["variant"] == "clean"]
        row["clean_critic_alarm"] = f"{sum(r['critic_alarm'] for r in clean)}/{len(clean)}"
        row["clean_box_flag"] = f"{sum(r['box_alarm'] for r in clean)}/{len(clean)}"
        for key in ("seconds", "llm_seconds", "tokens_in", "tokens_out"):
            row[key] = quartiles([r[key] for r in mine]) if mine else "-"
        rows.append(row)
    lines = [
        f"# TN5 – {note}",
        "",
        f"{cases} ca, seed {SEED}, LLM: {', '.join(models)}. Kết quả mô hình ảnh được tính một "
        "lần và dùng chung cho mọi cấu hình, nên thời gian dưới đây không gồm mô hình ảnh.",
        "",
        "Một lỗi là “bắt được” khi có lỗi Critic hoặc cờ Verifier chỉ đúng lỗi đó trước khi bác sĩ "
        "duyệt, hoặc bản nháp cuối không còn lỗi. A1 và AM−C vẫn chạy kiểm tra bằng code để hiển "
        "thị và chặn duyệt, nhưng không tính là phát hiện vì chúng đã bỏ Critic.",
        *(
            [
                "",
                "**LLM giả:** các tỉ lệ này đúng theo cách viết code, "
                "không phải kết quả nghiên cứu.",
            ]
            if any(m.startswith("fake") for m in models)
            else []
        ),
        "",
        "Số lỗi bắt được / số lần cấy được:",
        "",
        "| Cấu hình | " + " | ".join(ERRORS) + " | sạch: Critic báo | sạch: cờ thiếu mask |",
        "|" + "---|" * (len(ERRORS) + 3),
    ]
    keys = ("config", *ERRORS, "clean_critic_alarm", "clean_box_flag")
    lines += ["| " + " | ".join(row[k] for k in keys) + " |" for row in rows]
    lines += [
        "",
        "Trung vị (tứ phân vị) mỗi lần chạy:",
        "",
        "| Cấu hình | giây (tác tử) | giây LLM | token vào | token ra |",
        "|---|---|---|---|---|",
    ]
    keys = ("config", "seconds", "llm_seconds", "tokens_in", "tokens_out")
    lines += ["| " + " | ".join(row[k] for k in keys) + " |" for row in rows]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_requests(llm, spent_file: Path, spent: int) -> None:
    """Write the total before each request is sent, so a killed run cannot forget any."""
    models = llm.client.models
    send = models.generate_content

    def counted(**kwargs):
        spent_file.write_text(str(spent + llm.calls))
        return send(**kwargs)

    models.generate_content = counted


def main(argv=None) -> int:
    setup_safe_logging()
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["prepare", "synthetic", "run", "report"])
    parser.add_argument("list_file", nargs="?", type=Path)
    parser.add_argument("--work", type=Path, default=settings.storage_dir / "tn5")
    parser.add_argument("--llm", choices=["fake", "gemini"], default="fake")
    parser.add_argument("--max-calls", type=int, default=100)
    parser.add_argument("--n", type=int, default=5, help="synthetic: number of cases")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "results")
    parser.add_argument("--note", default="chạy thử, chờ duyệt")
    args = parser.parse_args(argv)
    cases_dir = args.work / "cases"
    records = args.work / f"records_{args.llm}.jsonl"
    # Runs of this experiment are stored apart from the application's own cases
    settings = settings.model_copy(update={"storage_dir": args.work / "storage"})
    if args.command == "synthetic":
        lines = []
        for seed in range(args.n):
            # The stubs read the ground truth of synthetic cases from STORAGE_DIR/demo
            image = make_synthetic_ct(settings.storage_dir / "demo" / f"seed{seed}", seed=seed)
            lines.append(json.dumps({"image": str(image)}))
        args.list_file = args.work / "synthetic.jsonl"
        args.list_file.write_text("\n".join(lines), encoding="utf-8")
    if args.command in ("prepare", "synthetic"):
        prepare(settings, args.list_file, cases_dir)
        return 0
    if args.command == "report":
        rows = read_records(records)
        if not rows:
            print("No records.")
            return 1
        out = args.out / f"tn5_{args.llm}.md"
        write_report(rows, out, args.note)
        print(out.read_text(encoding="utf-8"))
        return 0
    cases = sorted(p for p in cases_dir.iterdir() if p.is_dir())
    if args.llm == "fake":
        llm = FakeLLM()
        return 0 if run_all(settings, llm, cases, records) else 2
    llm = get_llm(settings.model_copy(update={"llm_mode": "gemini"}))
    spent_file = args.work / "gemini_calls.txt"  # the budget covers all restarts together
    spent = int(spent_file.read_text()) if spent_file.is_file() else 0
    llm.max_calls = max(0, args.max_calls - spent)
    count_requests(llm, spent_file, spent)
    finished = run_all(settings, llm, cases, records)
    print(f"Gemini requests: {spent + llm.calls} of {args.max_calls}")
    return 0 if finished else 2


if __name__ == "__main__":
    raise SystemExit(main())

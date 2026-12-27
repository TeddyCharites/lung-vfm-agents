import json
import random
import sys

import pytest

from lungvfm.agents.llm import FakeLLM, LLMQuotaError
from lungvfm.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "eval"))
import inject  # noqa: E402
import tn5_agents as tn5  # noqa: E402

TEMPLATE = """## Kết quả nốt phổi
- Nốt {nodule_1.id}: trục dài {nodule_1.diameter_mm} mm.
- Nốt {nodule_2.id}: trục dài {nodule_2.diameter_mm} mm.
## Giới hạn
Nghiên cứu."""
VALUES = {"nodule_1": 8.0, "nodule_2": 14.0}


@pytest.mark.parametrize("error", inject.TEXT_ERRORS)
def test_text_errors_are_planted_reproducibly_and_still_present(error):
    changed, planted = inject.inject_text(TEMPLATE, error, random.Random(1), VALUES)
    assert changed != TEMPLATE
    assert inject.inject_text(TEMPLATE, error, random.Random(1), VALUES)[0] == changed
    assert inject.still_present(error, planted, changed)
    assert not inject.still_present(error, planted, TEMPLATE)
    assert not inject.pointed_at(error, planted, ["Thiếu dòng: x"], [])


def test_swap_needs_two_nodules():
    one = TEMPLATE.replace("{nodule_2.diameter_mm}", "")
    assert inject.inject_text(one, "swapped_values", random.Random(0), VALUES) is None


def test_dropped_nodule_keeps_the_original_outputs():
    outputs = {"segment_nodule_medsam2": {"nodules": [{"id": 1}, {"id": 2}]}}
    changed, planted = inject.drop_nodule(outputs, random.Random(0))
    assert len(changed["segment_nodule_medsam2"]["nodules"]) == 1
    assert len(outputs["segment_nodule_medsam2"]["nodules"]) == 2
    assert inject.pointed_at("dropped_nodule", planted, [], [{"code": "box_without_mask"}])
    assert inject.still_present("dropped_nodule", planted, "")


@pytest.fixture
def work(settings, tmp_path):
    work = tmp_path / "tn5"
    assert tn5.main(["synthetic", "--n", "2", "--work", str(work)]) == 0
    return work


def test_full_run_catches_by_configuration_and_resumes(settings, work, tmp_path):
    config = settings.model_copy(update={"storage_dir": work / "storage"})
    cases = sorted((work / "cases").iterdir())
    path = work / "records.jsonl"
    assert tn5.run_all(config, FakeLLM(), cases, path)
    records = tn5.read_records(path)
    assert len(records) == 2 * 4 * 6

    def rate(config_name, error):
        wanted = (config_name, error)
        runs = [r for r in records if (r["config"], r["variant"]) == wanted and r["applicable"]]
        return sum(r["caught"] for r in runs), len(runs)

    for error in inject.TEXT_ERRORS:
        caught, total = rate("multi", error)
        assert total and caught == total, error
        assert rate("single", error)[0] == 0 and rate("multi_no_critic", error)[0] == 0, error
    assert rate("multi", "dropped_nodule") == (2, 2)
    assert rate("multi_no_verifier", "dropped_nodule")[0] == 0
    assert not any(r["critic_alarm"] for r in records if r["variant"] == "clean")

    seen = FakeLLM()
    assert tn5.run_all(config, seen, cases, path)
    assert seen.traces == []  # nothing is run twice
    tn5.write_report(records, tmp_path / "tn5.md", "chạy thử")
    assert "| AM | 2/2 |" in (tmp_path / "tn5.md").read_text(encoding="utf-8")


def test_quota_stops_and_keeps_what_is_done(settings, work):
    class Limited(FakeLLM):
        def generate(self, name, variables):
            if len(self.traces) >= 5:
                raise LLMQuotaError("spent")
            return super().generate(name, variables)

    config = settings.model_copy(update={"storage_dir": work / "storage"})
    path = work / "records.jsonl"
    assert not tn5.run_all(config, Limited(), sorted((work / "cases").iterdir()), path)
    assert 0 < len(tn5.read_records(path)) < 12
    json.loads(path.read_text().splitlines()[0])


def test_a_service_that_is_down_stops_the_run_early(settings, work):
    class Down(FakeLLM):
        def generate(self, name, variables):
            super().generate(name, variables)
            raise RuntimeError("503")

    config = settings.model_copy(update={"storage_dir": work / "storage"})
    llm = Down()
    assert not tn5.run_all(config, llm, sorted((work / "cases").iterdir()), work / "r.jsonl")
    assert len(llm.traces) == tn5.MAX_FAILURES_IN_A_ROW


def test_requests_are_counted_on_disk_before_they_are_sent(tmp_path):
    spent = tmp_path / "calls.txt"
    seen = []

    class Models:
        def generate_content(self, **kwargs):
            seen.append(spent.read_text())

    llm = type("L", (), {"calls": 3, "client": type("C", (), {"models": Models()})()})()
    tn5.count_requests(llm, spent, 10)
    llm.client.models.generate_content(model="m")
    assert seen == ["13"]

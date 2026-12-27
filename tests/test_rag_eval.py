import json

import pytest
import rag_eval

from lungvfm.rag import ingest
from lungvfm.rag import retriever as rt


def chunk(document="Doc A", section="Top > Sub Part", page=3, page_end=4):
    return ingest.Chunk("x", document, "1", section, page, page_end, None, "t", 1)


GOLD = rag_eval.Gold("doc a", "sub part", [4])


def test_strict_needs_document_section_and_page():
    assert rag_eval.strict(GOLD, chunk())
    assert not rag_eval.strict(GOLD, chunk(document="Doc B"))
    assert not rag_eval.strict(GOLD, chunk(section="Other"))
    assert not rag_eval.strict(GOLD, chunk(page=5, page_end=6))


def test_loose_ignores_the_section():
    assert rag_eval.loose(GOLD, chunk(section="Other"))
    assert not rag_eval.loose(GOLD, chunk(page=1, page_end=2))


def test_section_match_ignores_case_accents_and_uses_the_heading_path():
    assert rag_eval.section_matches(rag_eval.Gold("d", "TOP", [1]), chunk())
    assert rag_eval.section_matches(rag_eval.Gold("d", "Sub-Part", [1]), chunk())
    # a gold heading that is only longer than the chunk's last heading still matches it
    assert rag_eval.section_matches(rag_eval.Gold("d", "Top > Sub Part > Detail", [1]), chunk())
    assert not rag_eval.section_matches(rag_eval.Gold("d", "", [1]), chunk())


def test_gold_left_blank_is_not_scored():
    blank = {"gold": {"document": "", "section": "", "page": None}}
    assert rag_eval.Gold.from_query(blank) is None
    assert rag_eval.Gold.from_query({"gold": None}) is None
    assert rag_eval.Gold.from_query(
        {"gold": {"document": "d", "section": "s", "page": 2}}
    ).pages == [2]
    two_pages = {"gold": {"document": "d", "section": "s", "page": [2, 3]}}
    assert rag_eval.Gold.from_query(two_pages).pages == [2, 3]


def test_wilson_interval():
    low, high = rag_eval.wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3) and high == pytest.approx(0.9433, abs=1e-3)
    assert rag_eval.wilson(0, 0)[0] != rag_eval.wilson(0, 0)[0]  # nan


class FakeSearcher:
    """Returns, per query text, a fixed list of chunks."""

    def __init__(self, answers):
        self.answers = answers

    def search(self, query, mode, top_k):
        return [rt.Hit(c, 1.0 / (rank + 1)) for rank, c in enumerate(self.answers[query][:top_k])]


def test_metrics_and_output_files(tmp_path):
    right, wrong = chunk(), chunk(document="Doc B")
    queries = [
        {
            "id": "q1",
            "lang": "en",
            "query": "one",
            "answerable": True,
            "gold": vars(GOLD) | {"page": 4},
        },
        {
            "id": "q2",
            "lang": "en",
            "query": "two",
            "answerable": True,
            "gold": vars(GOLD) | {"page": 4},
        },
        {"id": "q3", "lang": "en", "query": "three", "answerable": True, "gold": None},
        {"id": "o1", "lang": "en", "query": "outside", "answerable": False, "gold": None},
    ]
    searcher = FakeSearcher(
        {"one": [right, wrong], "two": [wrong, wrong, right], "three": [wrong], "outside": [wrong]}
    )
    rows = rag_eval.evaluate(searcher, queries)
    assert {r["id"] for r in rows if r["scored"]} == {"q1", "q2"}
    # the top-1 score of out-of-scope queries is kept, for choosing a "not found" threshold later
    assert [r["top1_score"] for r in rows if r["id"] == "o1"] == ["1.0000"] * 4

    summary = {s["config"]: s for s in rag_eval.summarise(rows)}["rrf"]
    assert (summary["n"], summary["top1"], summary["top3"]) == (2, 1, 2)
    assert summary["mrr"] == pytest.approx((1 + 1 / 3) / 2)

    meta = {"embedder": "e@1", "reranker": "r@1", "index": "abcd1234"}
    rag_eval.write_results(tmp_path, rows, rag_eval.summarise(rows), meta)
    markdown = (tmp_path / "rag_eval.md").read_text(encoding="utf-8")
    assert "q3" in markdown and "chưa có đáp án" in markdown and "ngoài phạm vi" in markdown
    assert "e@1" in markdown and "abcd1234" in markdown
    assert "top1_score" in (tmp_path / "rag_eval.csv").read_text(encoding="utf-8").splitlines()[0]


def test_query_file_is_well_formed():
    queries = rag_eval.load_queries(rag_eval.REPO_ROOT / "eval" / "rag_queries.jsonl")
    assert len({q["id"] for q in queries}) == len(queries)
    answerable = sum(q["answerable"] for q in queries)
    assert answerable >= 30 and len(queries) - answerable >= 5
    for q in queries:
        json.dumps(q)
        assert q["query"].endswith("?") and len(q["query"].split()) <= 30  # short, own wording
        assert (q["gold"] is None) == (not q["answerable"])  # gold is filled for every answerable


def test_source_counts_and_the_report_line(tmp_path):
    gold = {"document": "d", "section": "s", "page": 1}
    queries = [
        {"id": "a", "answerable": True, "gold": gold, "gold_source": "ai_draft", "uncertain": True},
        {"id": "b", "answerable": True, "gold": gold, "gold_source": "ai_draft_verified"},
        {"id": "c", "answerable": True, "gold": {"document": "", "section": "", "page": None}},
        {"id": "o", "answerable": False, "gold": None},
    ]
    counts = rag_eval.source_counts(queries)
    assert counts == {
        "total": 3,
        "by_source": {"ai_draft": 1, "ai_draft_verified": 1, "none": 1},
        "verified": 1,
        "uncertain": 1,
    }
    rows = rag_eval.evaluate(FakeSearcher({"x": [chunk()]}), [{**q, "query": "x"} for q in queries])
    meta = {"embedder": "e", "reranker": "r", "index": "i"}
    rag_eval.write_results(tmp_path, rows, rag_eval.summarise(rows), meta, counts)
    text = (tmp_path / "rag_eval.md").read_text(encoding="utf-8")
    assert "Đáp án do AI soạn từ PDF, sinh viên kiểm tra 1/3 câu" in text
    assert "uncertain: 1" in text
    header = (tmp_path / "rag_eval.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "gold_source" in header and "uncertain" in header


def test_draft_gold_file_is_complete_and_marked():
    queries = rag_eval.load_queries(rag_eval.REPO_ROOT / "eval" / "rag_queries.jsonl")
    for q in queries:
        if q["answerable"]:
            assert rag_eval.Gold.from_query(q) is not None, q["id"]
            sources = {"ai_draft", rag_eval.CROSS_CHECKED, rag_eval.VERIFIED}
            assert q["gold_source"] in sources, q["id"]
            assert isinstance(q["uncertain"], bool)
        else:
            assert q["gold"] is None and "gold_source" not in q


def test_cross_checked_gold_says_the_student_has_not_checked(tmp_path):
    gold = {"document": "d", "section": "s", "page": 1}
    queries = [{"id": "a", "answerable": True, "gold": gold, "query": "x",
                "gold_source": rag_eval.CROSS_CHECKED}]  # fmt: skip
    rows = rag_eval.evaluate(FakeSearcher({"x": [chunk()]}), queries)
    meta = {"embedder": "e", "reranker": "r", "index": "i"}
    counts = rag_eval.source_counts(queries)
    rag_eval.write_results(tmp_path, rows, rag_eval.summarise(rows), meta, counts)
    text = (tmp_path / "rag_eval.md").read_text(encoding="utf-8")
    assert "(1/1); sinh viên chưa tự kiểm tra." in text and "CẢNH BÁO" not in text

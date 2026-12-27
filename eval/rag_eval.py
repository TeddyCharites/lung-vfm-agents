"""Citation accuracy of the guideline search on eval/rag_queries.jsonl (design.md 4.5, W1-5).

    uv run python eval/rag_eval.py

Four rankings are compared: vector, bm25, rrf, rrf_rerank. A hit is *correct* if its document,
section and page all match the answer written in the query file; it is *loosely correct* if
document and page match (section names are read from the PDF by font rules and may differ from
the heading a person writes). Only the queries whose answer is filled in are scored.

Chunking, models and rankings are fixed before this runs and are not tuned on these queries.
The output files hold ids, document, section, page and scores, never passage text.
"""

import argparse
import csv
import json
import math
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.rag import ingest
from lungvfm.rag import retriever as rt

CONFIGS = rt.MODES
DEPTH = 5  # ranks looked at for MRR
RESULT_NAME = "rag_eval"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c if c.isalnum() else " " for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


@dataclass
class Gold:
    document: str
    section: str
    pages: list[int]

    @classmethod
    def from_query(cls, query: dict) -> "Gold | None":
        raw = query.get("gold") or {}
        page = raw.get("page")
        pages = [page] if isinstance(page, int) else list(page or [])
        if not (raw.get("document", "").strip() and raw.get("section", "").strip() and pages):
            return None  # not filled in yet
        return cls(raw["document"], raw["section"], [int(p) for p in pages])


def document_matches(gold: Gold, chunk) -> bool:
    a, b = norm(gold.document), norm(chunk.document)
    return bool(a) and (a in b or b in a)


def page_matches(gold: Gold, chunk) -> bool:
    return any(chunk.page <= p <= chunk.page_end for p in gold.pages)


def section_matches(gold: Gold, chunk) -> bool:
    """The written heading is part of the chunk's heading path, or the chunk's own last heading is
    part of what was written. Case, punctuation and accents are ignored."""
    wanted, path = norm(gold.section), norm(chunk.section)
    last = norm(chunk.section.split(" > ")[-1])
    return bool(wanted) and (wanted in path or (bool(last) and last in wanted))


def strict(gold: Gold, chunk) -> bool:
    return (
        document_matches(gold, chunk) and section_matches(gold, chunk) and page_matches(gold, chunk)
    )


def loose(gold: Gold, chunk) -> bool:
    return document_matches(gold, chunk) and page_matches(gold, chunk)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def first_rank(gold: Gold, hits: list, test) -> int | None:
    return next((rank for rank, h in enumerate(hits[:DEPTH], start=1) if test(gold, h.chunk)), None)


def evaluate(searcher, queries: list[dict]) -> list[dict]:
    """One row per (query, config) with the top hits and their scores."""
    rows = []
    for query in queries:
        gold = Gold.from_query(query)
        for config in CONFIGS:
            hits = searcher.search(query["query"], config, DEPTH)
            top = hits[0] if hits else None
            strict_rank = first_rank(gold, hits, strict) if gold else None
            loose_rank = first_rank(gold, hits, loose) if gold else None
            rows.append(
                {
                    "id": query["id"],
                    "lang": query.get("lang", ""),
                    "answerable": query["answerable"],
                    "gold_source": query.get("gold_source", "") if gold else "",
                    "uncertain": bool(query.get("uncertain")) if gold else "",
                    "scored": gold is not None and query["answerable"],
                    "config": config,
                    "top1_document": top.chunk.document if top else "",
                    "top1_section": top.chunk.section if top else "",
                    "top1_page": top.chunk.page if top else "",
                    "top1_score": f"{top.score:.4f}" if top else "",
                    "strict_rank": strict_rank or "",
                    "loose_rank": loose_rank or "",
                    "top3": [
                        f"{h.chunk.document} | {h.chunk.section} | {h.chunk.page}" for h in hits[:3]
                    ],
                }
            )
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    summary = []
    for config in CONFIGS:
        scored = [r for r in rows if r["config"] == config and r["scored"]]
        n = len(scored)
        top1 = sum(r["strict_rank"] == 1 for r in scored)
        top3 = sum(isinstance(r["strict_rank"], int) and r["strict_rank"] <= 3 for r in scored)
        recall3 = sum(isinstance(r["loose_rank"], int) and r["loose_rank"] <= 3 for r in scored)
        mrr = (
            sum(1 / r["strict_rank"] for r in scored if isinstance(r["strict_rank"], int)) / n
            if n
            else math.nan
        )
        summary.append(
            {
                "config": config,
                "n": n,
                "top1": top1,
                "top1_ci": wilson(top1, n),
                "top3": top3,
                "top3_ci": wilson(top3, n),
                "recall3_loose": recall3,
                "recall3_ci": wilson(recall3, n),
                "mrr": mrr,
            }
        )
    return summary


def _pct(value: int, n: int, ci: tuple[float, float]) -> str:
    return "n/a" if n == 0 else f"{value / n:.2f} ({value}/{n}; 95% CI {ci[0]:.2f}-{ci[1]:.2f})"


VERIFIED = "ai_draft_verified"  # checked by the student
CROSS_CHECKED = "ai_cross_checked"  # compared with the PDFs by a second, independent AI pass


def source_counts(queries: list[dict]) -> dict:
    """How many answerable queries have each gold_source ("" = no answer written yet), and how
    many drafts are flagged uncertain. The student's checking is what turns a draft into a
    reference, so the report must say how much of it happened."""
    answerable = [q for q in queries if q["answerable"]]
    by_source: dict[str, int] = {}
    for q in answerable:
        key = (q.get("gold_source") or "none") if Gold.from_query(q) else "none"
        by_source[key] = by_source.get(key, 0) + 1
    return {
        "total": len(answerable),
        "by_source": by_source,
        "verified": by_source.get(VERIFIED, 0),
        "uncertain": sum(bool(q.get("uncertain")) for q in answerable if Gold.from_query(q)),
    }


def write_results(
    out: Path, rows: list[dict], summary: list[dict], meta: dict, counts: dict | None = None
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{RESULT_NAME}.csv", "w", newline="", encoding="utf-8") as handle:
        fields = [k for k in rows[0] if k != "top3"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(out / f"{RESULT_NAME}_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["config", "n_scored", "top1_citation_acc", "top3_citation_acc", "recall3_doc_page",
             "mrr", "embedder", "reranker", "index_sha256"]
        )  # fmt: skip
        for s in summary:
            n = s["n"]
            row = [s["config"], n]
            row += [f"{s[k] / n:.4f}" if n else "" for k in ("top1", "top3", "recall3_loose")]
            row += [
                f"{s['mrr']:.4f}" if n else "",
                meta["embedder"],
                meta["reranker"],
                meta["index"],
            ]
            writer.writerow(row)
    total = len({r["id"] for r in rows})
    scored = len({r["id"] for r in rows if r["scored"]})
    lines = [
        "# Đánh giá tìm hướng dẫn lâm sàng (RAG)",
        "",
        f"- Ngày chạy: {date.today().isoformat()}; số câu: {total}; đã có đáp án để chấm: {scored}",
        f"- Embedding: {meta['embedder']}; reranker: {meta['reranker']}; chỉ mục: {meta['index']}",
        f"- Chunk {ingest.MIN_TOKENS}-{ingest.MAX_TOKENS} token, chồng lấp {ingest.OVERLAP:.0%}; "
        f"RRF k={rt.RRF_K}; seed: không có (không ngẫu nhiên)",
        "- Đúng = cùng tài liệu, mục và trang (trang PDF đếm từ 1).",
        *(_source_lines(counts) if counts else []),
        "- Recall@3 chỉ xét tài liệu và trang.",
        "- Không tinh chỉnh chunk hay tham số trên bộ câu này. n nhỏ: đọc cùng khoảng tin cậy.",
        "",
        "| Cấu hình | Top-1 đúng | Top-3 đúng | Recall@3 (tài liệu+trang) | MRR |",
        "|---|---|---|---|---|",
    ]
    for s in summary:
        n = s["n"]
        mrr = "n/a" if n == 0 else f"{s['mrr']:.3f}"
        lines.append(
            f"| {s['config']} | {_pct(s['top1'], n, s['top1_ci'])} "
            f"| {_pct(s['top3'], n, s['top3_ci'])} "
            f"| {_pct(s['recall3_loose'], n, s['recall3_ci'])} | {mrr} |"
        )
    lines += [
        "",
        "## Từng câu: kết quả đứng đầu (chỉ id, tài liệu, mục, trang, điểm)",
        "",
        "| Câu | Cấu hình | Tài liệu | Mục | Trang | Điểm | Đúng |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "" if not r["scored"] else ("có" if r["strict_rank"] == 1 else "không")
        if not r["answerable"]:
            mark = "ngoài phạm vi"
        elif not r["scored"]:
            mark = "chưa có đáp án"
        lines.append(
            f"| {r['id']} | {r['config']} | {r['top1_document']} | {r['top1_section']} "
            f"| {r['top1_page']} | {r['top1_score']} | {mark} |"
        )
    (out / f"{RESULT_NAME}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _source_lines(counts: dict) -> list[str]:
    parts = ", ".join(f"{name}: {n}" for name, n in sorted(counts["by_source"].items()))
    verified, total = counts["verified"], counts["total"]
    breakdown = f"- Số câu theo gold_source: {parts}; câu đánh dấu uncertain: {counts['uncertain']}"
    cross = counts["by_source"].get(CROSS_CHECKED, 0)
    if cross == total:
        return [
            "- Đáp án do AI soạn từ PDF và được một lượt AI độc lập thứ hai đối chiếu với PDF "
            f"({cross}/{total}); sinh viên chưa tự kiểm tra.",
            breakdown,
        ]
    warning = []
    if verified < total:
        state = "chưa được" if verified == 0 else "mới được một phần"
        warning = [
            f"- **CẢNH BÁO: đáp án {state} sinh viên kiểm tra, {verified}/{total}. "
            "Số dưới đây là tạm, chưa dùng trong báo cáo.**"
        ]
    return [
        *warning,
        f"- Đáp án do AI soạn từ PDF, sinh viên kiểm tra {verified}/{total} câu",
        breakdown,
    ]


def load_queries(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--queries", type=Path, default=REPO_ROOT / "eval" / "rag_queries.jsonl")
    args = parser.parse_args(argv)
    settings = load_settings()
    models = settings.data_dir / "models" / "rag"
    try:
        searcher = rt.Retriever(
            settings.storage_dir / "rag" / "index",
            rt.SentenceTransformerEmbedder(models, settings.rag.device),
            rt.CrossEncoderReranker(models, settings.rag.device),
            settings.rag.candidates,
        )
    except (rt.IndexMissingError, rt.ModelMissingError) as error:
        print(error, file=sys.stderr)
        return 2
    queries = load_queries(args.queries)
    rows = evaluate(searcher, queries)
    meta = {
        "embedder": f"{searcher.embedder.name}@{searcher.embedder.version}",
        "reranker": f"{searcher.reranker.name}@{searcher.reranker.version}",
        "index": searcher.meta["chunks_sha256"][:8],
    }
    summary = summarise(rows)
    counts = source_counts(queries)
    write_results(REPO_ROOT / "eval" / "results", rows, summary, meta, counts)
    print(f"gold_source: {counts['by_source']}, uncertain: {counts['uncertain']}")
    missing = [q["id"] for q in queries if q["answerable"] and Gold.from_query(q) is None]
    if missing:
        print(f"{len(missing)} queries have no answer yet (not scored): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

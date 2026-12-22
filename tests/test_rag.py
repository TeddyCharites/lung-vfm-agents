import re

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from lungvfm.rag import ingest, search  # noqa: E402
from lungvfm.rag import retriever as rt  # noqa: E402
from lungvfm.tool_io import GuidelineQuery  # noqa: E402


# ---------- ingest: a PDF made here, so no guideline text is involved ----------
def _paragraph(word: str, lines: int) -> list[str]:
    return [" ".join(f"{word}{i}x{j}" for j in range(12)) + "." for i in range(lines)]


def make_pdf(path):
    plt.rcParams["pdf.fonttype"] = 42
    pages = [
        [("Alpha Topic", 16, True)] + [(t, 9, False) for t in _paragraph("a", 12)]
        + [("Beta Topic", 16, True), ("Detail Part", 11, True)]
        + [(t, 9, False) for t in _paragraph("b", 30)],
        [(t, 9, False) for t in _paragraph("c", 30)]
        + [("References", 16, True)] + [(t, 9, False) for t in _paragraph("ref", 5)],
    ]  # fmt: skip
    with PdfPages(path) as pdf:
        for items in pages:
            fig = plt.figure(figsize=(8.5, 11))
            y = 0.96
            for text, size, bold in items:
                fig.text(0.06, y, text, fontsize=size, fontweight="bold" if bold else "normal")
                y -= 0.0075 + size * 0.0016
            fig.text(0.06, 0.02, "Page footer", fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)


PROFILE = ingest.Profile(
    key="synthetic",
    document="Test Guide",
    version="1",
    heading_level=lambda f: 1 if "Bold" in f.style.font and f.style.size >= 14
    else (2 if "Bold" in f.style.font and f.style.size >= 10 else None),
    skip=re.compile(r"^Page footer"),
    stop=re.compile(r"^References$"),
    min_tokens=0,
)  # fmt: skip


def test_pdf_is_cut_at_headings_with_real_pages(tmp_path):
    make_pdf(tmp_path / "g.pdf")
    units, printed = ingest.read_document(tmp_path / "g.pdf", PROFILE)
    chunks = ingest.chunk_units(units, printed, PROFILE)

    sections = [c.section for c in chunks]
    assert sections[0] == "Alpha Topic" and "Beta Topic > Detail Part" in sections
    assert not any("References" in s for s in sections)  # the list of references is dropped
    assert all("Page footer" not in c.text and "ref0x0" not in c.text for c in chunks)
    assert chunks[0].page == 1 and all(c.document == "Test Guide" for c in chunks)
    # the text after the heading on page 1 continues on page 2: each piece has its own pages
    beta = [c for c in chunks if c.section.startswith("Beta")]
    assert len(beta) >= 2 and beta[0].page == 1 and beta[-1].page_end == 2
    assert all(c.tokens <= ingest.MAX_TOKENS + 40 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_text_is_split_with_overlap():
    sentences = [f"Sentence number {i} says something useful about nodules." for i in range(120)]
    text = " ".join(sentences)
    pieces = ingest._pieces(text, ingest.MAX_TOKENS, ingest.OVERLAP)
    assert len(pieces) >= 2
    for (begin, end), (next_begin, _) in zip(pieces, pieces[1:], strict=False):
        assert ingest.count_tokens(text[begin:end]) <= ingest.MAX_TOKENS
        assert next_begin < end  # the next piece starts inside the previous one
        assert text[next_begin:end]  # and the repeated part is whole sentences
    assert text[pieces[0][0] :].startswith("Sentence number 0") and text.endswith(
        text[pieces[-1][0] : pieces[-1][1]][-20:]
    )


def test_hyphenated_line_ends_are_joined():
    assert ingest._join(["pulmonary nod-", "ule is small", "a well- known fact"]) == (
        "pulmonary nodule is small a well- known fact"
    )


@pytest.mark.parametrize(
    ("line", "kind"),
    [("0 Inconclusive", "cat"), ("2", "cat"), ("4B", "cat"), ("4X", "cat"),
     ("8 Slow-Growing Nodules:", "note"), ("12 Category 0 — Suspected Infectious:", "note"),
     ("2 Nodule Measurement: To calculate the mean", "note")],
)  # fmt: skip
def test_lung_rads_markers(line, kind):
    assert ingest.LUNG_RADS_MARKER.match(line).group(kind)


@pytest.mark.parametrize(
    "line", ["3 and 4. A negative screen", "• 12-month screening CT", "(Note 4)", "6 mm", "5 or 6"]
)
def test_lung_rads_text_is_not_a_marker(line):
    assert not ingest.LUNG_RADS_MARKER.match(line)


# ---------- retriever with fake models ----------
class FakeEmbedder:
    name, version = "fake-embedder", "1"

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for token in rt.tokenize(text):
                vectors[row, hash(token) % 64] += 1.0
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class ReverseReranker:
    name, version = "fake-reranker", "1"

    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]  # prefers the last candidate


def _chunks():
    topics = {
        "solid": "solid nodule follow up interval months low risk",
        "airway": "airway nodule segmental subsegmental endobronchial",
        "fibrosis": "pulmonary fibrosis forced vital capacity decline progression",
        "cyst": "atypical pulmonary cyst thick walled multilocular",
    }
    return [
        ingest.Chunk(f"c{i}", "Test Guide", "1", name, 3 + i, 3 + i, None, text, 10)
        for i, (name, text) in enumerate(topics.items())
    ]


@pytest.fixture
def index(tmp_path):
    rt.build_index(_chunks(), FakeEmbedder(), tmp_path / "index", {"a.pdf": "abc"})
    return tmp_path / "index"


def test_rrf_is_the_sum_of_reciprocal_ranks():
    fused = dict(rt.rrf([[1, 2, 3], [3, 2, 1]]))
    assert fused[2] == pytest.approx(2 / 62)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 63)
    assert [i for i, _ in rt.rrf([[1, 2, 3], [3, 2, 1]])] == [1, 3, 2]
    assert rt.rrf([]) == []


def test_every_mode_finds_the_matching_chunk_and_rerank_reorders(index):
    found = rt.Retriever(index, FakeEmbedder(), ReverseReranker(), candidates=4)
    for mode in ("vector", "bm25", "rrf"):
        hits = found.search("airway nodule segmental", mode, top_k=3)
        assert hits[0].chunk.section == "airway", mode
    reranked = found.search("airway nodule segmental", "rrf_rerank", top_k=3)
    assert reranked[0].chunk.section != "airway"  # the fake reranker put the last candidate first
    assert len(reranked) == 3
    assert "fake-embedder@1" in found.version and "fake-reranker@1" in found.version
    assert found.version.endswith(found.meta["chunks_sha256"][:8])
    found.close()


def test_bm25_returns_nothing_for_unknown_words(index):
    found = rt.Retriever(index, FakeEmbedder())
    assert found.search("zzzz qqqq", "bm25", top_k=3) == []
    found.close()


def test_missing_index_and_wrong_embedder_are_explicit(tmp_path, index):
    with pytest.raises(rt.IndexMissingError):
        rt.Retriever(tmp_path / "nothing", FakeEmbedder())

    class Other(FakeEmbedder):
        version = "2"

    with pytest.raises(ValueError, match="rebuild"):
        rt.Retriever(index, Other())
    with pytest.raises(rt.ModelMissingError):
        rt.Retriever(index, None).search("q", "rrf_rerank")


def test_missing_model_folders_are_a_clear_error(tmp_path):
    with pytest.raises(rt.ModelMissingError, match="download_rag_models"):
        rt.SentenceTransformerEmbedder(tmp_path)
    with pytest.raises(rt.ModelMissingError, match="download_rag_models"):
        rt.CrossEncoderReranker(tmp_path)


# ---------- the tool ----------
def _query(tmp_path, **fields):
    base = {"study_id": "s", "query": "airway nodule", "rag_dir": tmp_path / "x",
            "models_dir": tmp_path / "m"}  # fmt: skip
    return GuidelineQuery(**(base | fields))


def test_tool_without_index_is_unavailable_and_empty(tmp_path):
    for inp in (_query(tmp_path), GuidelineQuery(study_id="s", query="q")):
        result = search.search_guidelines(inp)
        assert result.status == "model_unavailable" and result.hits == []
        assert result.model.name == "hybrid-rag" and result.warnings


def test_tool_with_index_but_no_models_is_an_error_not_a_fallback(tmp_path, index):
    result = search.search_guidelines(_query(tmp_path, rag_dir=index))
    assert result.status == "error" and result.hits == []
    assert "download_rag_models" in result.warnings[0]


def test_tool_returns_cited_passages(tmp_path, index, monkeypatch):
    found = rt.Retriever(index, FakeEmbedder(), ReverseReranker(), candidates=4)
    monkeypatch.setattr(search, "load_retriever", lambda *args: found)
    result = search.search_guidelines(_query(tmp_path, rag_dir=index, top_k=2))
    assert result.status == "ok" and len(result.hits) == 2
    hit = result.hits[0]
    assert hit.citation == f"[Test Guide, mục {hit.section}, trang {hit.page}]"
    assert result.model.version == found.version  # models and index are named
    found.close()


def test_citation_cannot_break_its_own_format():
    chunk = ingest.Chunk("x", "Doc A", "1", "Age, Sex [part 2]", 7, 8, None, "t", 1)
    cite = search.citation(chunk)
    assert cite == "[Doc A, mục Age; Sex (part 2), trang 7]"
    from lungvfm.agents import report

    assert report.CITATION.search(report.normalise(cite))

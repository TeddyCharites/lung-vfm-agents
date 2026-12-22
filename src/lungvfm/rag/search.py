"""`search_guidelines`: passages from the guideline index with citations built by code."""

import functools
import logging
from pathlib import Path

from lungvfm import schemas
from lungvfm.rag import retriever as rt
from lungvfm.rag.ingest import Chunk
from lungvfm.tool_io import GuidelineQuery

log = logging.getLogger(__name__)
TOOL_NAME = "hybrid-rag"


def citation(chunk: Chunk) -> str:
    """[document, mục section, trang N]. Commas and brackets in a heading would break the format
    that the Critic parses, so they are replaced."""
    section = chunk.section.replace(",", ";").replace("[", "(").replace("]", ")")
    return f"[{chunk.document}, mục {section}, trang {chunk.page}]"


def to_hit(chunk: Chunk) -> schemas.GuidelineHit:
    return schemas.GuidelineHit(
        document=chunk.document,
        version=chunk.version,
        section=chunk.section,
        page=chunk.page,
        page_end=chunk.page_end,
        printed_page=chunk.printed_page,
        text=chunk.text,
        citation=citation(chunk),
    )


@functools.lru_cache(maxsize=2)
def load_retriever(
    rag_dir: Path, models_dir: Path, rerank: bool, candidates: int, device: str, built_at: int
) -> rt.Retriever:
    """Models are loaded once per process; they are large. `built_at` (mtime of index.json) is
    part of the cache key, so an index rebuilt while the app runs is loaded again."""
    embedder = rt.SentenceTransformerEmbedder(models_dir, device)
    reranker = rt.CrossEncoderReranker(models_dir, device) if rerank else None
    return rt.Retriever(rag_dir, embedder, reranker, candidates)


def search_guidelines(inp: GuidelineQuery) -> schemas.GuidelineResult:
    """Top passages for a query. No index: model_unavailable. A model that cannot be loaded:
    error with the reason; nothing is replaced by another method."""
    unavailable = schemas.ModelInfo(name=TOOL_NAME, version="unavailable")

    def result(status: str, model=unavailable, **fields) -> schemas.GuidelineResult:
        return schemas.GuidelineResult(study_id=inp.study_id, model=model, status=status, **fields)

    if inp.rag_dir is None or inp.models_dir is None:
        return result("model_unavailable", warnings=["Guideline index is not configured."])
    if not (Path(inp.rag_dir) / rt.META_FILE).is_file():  # before loading two large models
        return result(
            "model_unavailable", warnings=["Guideline index not built: run build_rag_index.py."]
        )
    try:
        found = load_retriever(
            Path(inp.rag_dir),
            Path(inp.models_dir),
            inp.rerank,
            inp.candidates,
            inp.device,
            (Path(inp.rag_dir) / rt.META_FILE).stat().st_mtime_ns,
        )
    except rt.IndexMissingError:
        return result(
            "model_unavailable", warnings=["Guideline index not built: run build_rag_index.py."]
        )
    except rt.ModelMissingError as error:
        return result("error", warnings=[str(error)])
    mode = "rrf_rerank" if inp.rerank else "rrf"
    hits = found.search(inp.query, mode, inp.top_k)
    return result(
        "ok",
        model=schemas.ModelInfo(name=TOOL_NAME, version=found.version),
        hits=[to_hit(h.chunk) for h in hits],
    )

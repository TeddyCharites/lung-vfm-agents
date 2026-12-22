"""Hybrid retrieval over the guideline chunks (design.md 4.5).

Four ways to rank, so the evaluation can compare them: "vector" (bge-m3), "bm25", "rrf" (both,
merged by reciprocal rank fusion, k=60) and "rrf_rerank" (the RRF list re-ordered by the
bge-reranker-v2-m3 cross-encoder). Models are loaded only from local folders: a missing model is a
clear error, never a silent switch to another method, and no network is used at search time.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from lungvfm.rag.ingest import CHUNKS_FILE, Chunk, read_chunks

MODES = ("vector", "bm25", "rrf", "rrf_rerank")
RRF_K = 60
META_FILE = "index.json"
COLLECTION = "guidelines"
EMBEDDER_DIR, RERANKER_DIR = "bge-m3", "bge-reranker-v2-m3"
# Pinned Hugging Face commits (see scripts/download_rag_models.py)
EMBEDDER_REPO, EMBEDDER_REVISION = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"
RERANKER_REPO, RERANKER_REVISION = (
    "BAAI/bge-reranker-v2-m3",
    "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
)


class IndexMissingError(FileNotFoundError):
    """The index was not built yet: run scripts/build_rag_index.py."""


class ModelMissingError(FileNotFoundError):
    """A model folder is absent: run scripts/download_rag_models.py."""


class Embedder(Protocol):
    name: str
    version: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    name: str
    version: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass
class Hit:
    chunk: Chunk
    score: float  # of the ranking that produced it: cosine, BM25, RRF or reranker score


def chunk_text_for_models(chunk: Chunk) -> str:
    """What is embedded, indexed and reranked: the section name helps a short chunk."""
    return f"{chunk.document} | {chunk.section}\n{chunk.text}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())


class SentenceTransformerEmbedder:
    def __init__(self, models_dir: Path, device: str = "cpu"):
        path = Path(models_dir) / EMBEDDER_DIR
        if not path.is_dir():
            raise ModelMissingError("Embedding model not found: run download_rag_models.py")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(path), device=device, local_files_only=True)
        self.name, self.version = EMBEDDER_REPO, EMBEDDER_REVISION[:8]

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=8))


class CrossEncoderReranker:
    def __init__(self, models_dir: Path, device: str = "cpu"):
        path = Path(models_dir) / RERANKER_DIR
        if not path.is_dir():
            raise ModelMissingError("Reranker model not found: run download_rag_models.py")
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(path), device=device, local_files_only=True)
        self.name, self.version = RERANKER_REPO, RERANKER_REVISION[:8]

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=4)]


def build_index(
    chunks: list[Chunk], embedder: Embedder, out: Path, sources: dict[str, str] | None = None
) -> Path:
    """Write chunks, the Qdrant collection and index.json (what the index was built from)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in chunks]
    (out / CHUNKS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    vectors = embedder.encode([chunk_text_for_models(c) for c in chunks])
    store = out / "qdrant_local"
    client = QdrantClient(path=str(store))
    try:
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=i, vector=v.tolist(), payload={"chunk_id": c.id})
                for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )
    finally:
        client.close()
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    meta = {
        "chunks": len(chunks),
        "chunks_sha256": digest,
        "embedder": {"name": embedder.name, "version": embedder.version},
        "source_pdfs_sha256": sources or {},
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of rankings (lists of ids, best first): sum of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class Retriever:
    def __init__(
        self,
        index_dir: Path,
        embedder: Embedder | None,
        reranker: Reranker | None = None,
        candidates: int = 20,
    ):
        index_dir = Path(index_dir)
        if not (index_dir / META_FILE).is_file():
            raise IndexMissingError("Guideline index not built: run scripts/build_rag_index.py")
        self.meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
        self.chunks = read_chunks(index_dir / CHUNKS_FILE)
        if embedder is not None and embedder.version != self.meta["embedder"]["version"]:
            raise ValueError("Index was built with another embedding model: rebuild it")
        self.embedder, self.reranker, self.candidates = embedder, reranker, candidates
        self.bm25 = BM25Okapi([tokenize(chunk_text_for_models(c)) for c in self.chunks])
        self.client = QdrantClient(path=str(index_dir / "qdrant_local"))

    def close(self) -> None:
        self.client.close()

    def _vector(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.embedder is None:
            raise ModelMissingError("Embedding model not loaded")
        vector = self.embedder.encode([query])[0].tolist()
        found = self.client.query_points(COLLECTION, query=vector, limit=k).points
        return [(int(p.id), float(p.score)) for p in found]

    def _bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def search(self, query: str, mode: str = "rrf_rerank", top_k: int = 5) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = max(self.candidates, top_k)
        if mode == "vector":
            ranked = self._vector(query, top_k)
        elif mode == "bm25":
            ranked = self._bm25(query, top_k)
        else:
            fused = rrf(
                [[i for i, _ in self._vector(query, n)], [i for i, _ in self._bm25(query, n)]]
            )
            if mode == "rrf":
                ranked = fused[:top_k]
            else:
                if self.reranker is None:
                    raise ModelMissingError("Reranker not loaded")
                pool = [i for i, _ in fused[:n]]
                scores = self.reranker.score(
                    query, [chunk_text_for_models(self.chunks[i]) for i in pool]
                )
                order = sorted(zip(pool, scores, strict=True), key=lambda pair: -pair[1])
                ranked = order[:top_k]
        return [Hit(self.chunks[i], score) for i, score in ranked]

    @property
    def version(self) -> str:
        """Models and index behind a result, for the `model` field of the tool output."""
        parts = [f"{self.meta['embedder']['name']}@{self.meta['embedder']['version']}"]
        if self.reranker is not None:
            parts.append(f"{self.reranker.name}@{self.reranker.version}")
        return "+".join(parts) + f"+index:{self.meta['chunks_sha256'][:8]}"

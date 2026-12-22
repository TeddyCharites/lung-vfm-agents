"""Cut the guideline PDFs into chunks, embed them and build the index (run after the download).

    uv run python scripts/build_rag_index.py

Reads $DATA_DIR/guidelines/*.pdf, writes $STORAGE_DIR/rag/index (never inside the repository).
Embedding about a hundred chunks with bge-m3 on the CPU takes a few minutes.
"""

import sys

from lungvfm.config import load_settings
from lungvfm.rag import ingest
from lungvfm.rag import retriever as rt


def main() -> int:
    settings = load_settings()
    chunks, digests = ingest.ingest_all(settings.data_dir / "guidelines")
    print(f"{len(chunks)} chunks from {len(digests)} PDFs", flush=True)
    try:
        embedder = rt.SentenceTransformerEmbedder(
            settings.data_dir / "models" / "rag", settings.rag.device
        )
    except rt.ModelMissingError as error:
        print(error, file=sys.stderr)
        return 2
    out = rt.build_index(chunks, embedder, settings.storage_dir / "rag" / "index", digests)
    print(f"Index written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

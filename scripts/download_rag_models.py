"""Download bge-m3 (embedding) and bge-reranker-v2-m3 into $DATA_DIR/models/rag (about 4.6 GB).

    uv run python scripts/download_rag_models.py

Pinned to the Hugging Face commits in lungvfm.rag.retriever. Only the files the code loads are
fetched (no ONNX copies, no images). bge-m3 is MIT, bge-reranker-v2-m3 is Apache 2.0.
Run it in tmux: it takes a while.
"""

import sys

from huggingface_hub import snapshot_download

from lungvfm.config import load_settings
from lungvfm.rag import retriever as rt

PLAN = [
    (
        rt.EMBEDDER_REPO,
        rt.EMBEDDER_REVISION,
        rt.EMBEDDER_DIR,
        ["*.json", "pytorch_model.bin", "sentencepiece.bpe.model", "1_Pooling/*"],
    ),
    (
        rt.RERANKER_REPO,
        rt.RERANKER_REVISION,
        rt.RERANKER_DIR,
        ["*.json", "model.safetensors", "sentencepiece.bpe.model"],
    ),
]


def main() -> int:
    target = load_settings().data_dir / "models" / "rag"
    for repo, revision, folder, patterns in PLAN:
        print(f"{repo}@{revision[:8]} -> {target / folder}", flush=True)
        snapshot_download(
            repo, revision=revision, local_dir=target / folder, allow_patterns=patterns
        )
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build (or rebuild) the dense vector index over the processed chunks."""

from __future__ import annotations

import json
import logging
import sys
import time

from src import config
from src.retrieval.dense_retriever import DenseRetriever


def load_chunks(path=None) -> list[dict]:
    path = path or config.CHUNKS_PATH
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_index(chunk_path=None, show_progress: bool = False, variant: str = "hybrid"):
    """Build the dense index. ``variant='baseline'`` indexes the fixed-size
    baseline chunks used by the dense-only baseline system."""
    if variant == "baseline":
        chunk_path = chunk_path or config.PROCESSED_DIR / "chunks_baseline.jsonl"
        out_path = config.PROCESSED_DIR / "index_baseline.npz"
    else:
        chunk_path = chunk_path or config.CHUNKS_PATH
        out_path = config.INDEX_PATH
    chunks = load_chunks(chunk_path)
    t0 = time.time()
    retriever = DenseRetriever()
    retriever.build(chunks, show_progress=show_progress)
    retriever.save(out_path)
    logging.getLogger(__name__).info(
        "Indexed %d chunks (%s) in %.1fs -> %s",
        len(chunks),
        variant,
        time.time() - t0,
        out_path,
    )
    return retriever


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    variants = ["hybrid", "baseline"] if "--all" in sys.argv else ["hybrid"]
    for v in variants:
        build_index(show_progress="--progress" in sys.argv, variant=v)

"""Application pipeline: loads the corpus once and wires retrieval + generation.

Three variants exist so the baselines and the final system can be compared
with identical generation and citation policy:

``bm25``     BM25 only, baseline fixed-size chunks
``dense``    dense only, baseline fixed-size chunks
``hybrid``   BM25 + dense + RRF, structure/table-aware chunks  (final system)
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src import config
from src.generation.answer_generator import AnswerGenerator, AnswerResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

VARIANTS = ("hybrid", "bm25", "dense")


def load_jsonl(path) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class Pipeline:
    variant: str = "hybrid"
    chunks: List[Dict] = field(default_factory=list)
    retriever: Optional[HybridRetriever] = None
    generator: Optional[AnswerGenerator] = None
    ready: bool = False
    error: Optional[str] = None

    # ------------------------------------------------------------------
    @property
    def chunk_method(self) -> str:
        return "baseline" if self.variant in ("bm25", "dense") else "structured"

    def chunks_for(self, document_id: str) -> List[Dict]:
        return [c for c in self.chunks if c["document_id"] == document_id]

    def answer(
        self,
        question: str,
        document_id: str,
        *,
        force_extractive: bool = False,
    ) -> AnswerResult:
        if not self.ready or self.generator is None:
            raise RuntimeError(self.error or "Pipeline is not ready")
        mode = self.variant if self.variant in VARIANTS else "hybrid"
        return self.generator.answer(
            question,
            document_id,
            retrieval_mode=mode,
            force_extractive=force_extractive,
        )


def _index_path_for(variant: str):
    if variant in ("bm25", "dense"):
        return config.PROCESSED_DIR / "index_baseline.npz"
    return config.INDEX_PATH


def _chunks_path_for(variant: str):
    if variant in ("bm25", "dense"):
        return config.PROCESSED_DIR / "chunks_baseline.jsonl"
    return config.CHUNKS_PATH


def build_pipeline(variant: str = "hybrid", force: bool = False) -> Pipeline:
    """Build (or rebuild) a pipeline variant."""
    pipe = Pipeline(variant=variant)
    try:
        chunks_path = _chunks_path_for(variant)
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"{chunks_path} is missing - run `python -m scripts.setup_data` first"
            )
        pipe.chunks = load_jsonl(chunks_path)

        bm25 = BM25Retriever(pipe.chunks)

        dense: Optional[DenseRetriever] = None
        index_path = _index_path_for(variant)
        if variant in ("dense", "hybrid"):
            if index_path.exists():
                dense = DenseRetriever.load(index_path)
                if len(dense.chunks) != len(pipe.chunks):
                    raise ValueError(
                        f"Index/chunk mismatch for {variant}: "
                        f"{len(dense.chunks)} embeddings vs {len(pipe.chunks)} chunks"
                    )
            else:
                raise FileNotFoundError(
                    f"{index_path} is missing - run `python -m scripts.build_index`"
                )

        pipe.retriever = HybridRetriever(bm25=bm25, dense=dense)
        pipe.generator = AnswerGenerator(pipe.retriever)
        pipe.ready = True
        pipe.error = None
        logger.info(
            "Pipeline '%s' ready (%d chunks, method=%s)",
            variant,
            len(pipe.chunks),
            pipe.chunk_method,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        logger.exception("Pipeline '%s' failed to build", variant)
        pipe.ready = False
        pipe.error = str(exc)
    return pipe


# --------------------------------------------------------------------------
# Process-wide cache (Streamlit-safe: one build per process)
# --------------------------------------------------------------------------
_LOCK = threading.Lock()
_CACHE: Dict[str, Pipeline] = {}
_LOADED: Dict[str, bool] = {}


def get_pipeline(variant: str = "hybrid") -> Pipeline:
    with _LOCK:
        if variant not in _CACHE or not _LOADED.get(variant):
            _CACHE[variant] = build_pipeline(variant)
            _LOADED[variant] = True
        return _CACHE[variant]


def warm_up(variants: Optional[List[str]] = None) -> Dict[str, bool]:
    return {v: get_pipeline(v).ready for v in (variants or ["hybrid"])}


def corpus_stats() -> Dict:
    """Small summary used by the UI header."""
    stats = {"documents": len(config.DOCUMENTS), "chunks": 0, "tables": 0}
    if config.CHUNKS_PATH.exists():
        chunks = load_jsonl(config.CHUNKS_PATH)
        stats["chunks"] = len(chunks)
        stats["tables"] = sum(1 for c in chunks if c["content_type"] == "table")
    return stats

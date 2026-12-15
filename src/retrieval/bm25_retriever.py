"""BM25 keyword retrieval (rank-bm25) with per-document indexes.

Per-document indexes make document isolation structural rather than a filter:
when the user selects the RBI KYC directions, no other PDF can ever enter the
candidate set.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from src import config
from src.retrieval.tokenizer import tokenize

logger = logging.getLogger(__name__)


class BM25Retriever:
    """Keyword retriever over the frozen corpus."""

    def __init__(
        self,
        chunks: Optional[Sequence[Dict]] = None,
        k1: float = config.BM25_K1,
        b: float = config.BM25_B,
    ):
        self.k1 = k1
        self.b = b
        self._by_doc: Dict[str, List[Dict]] = {}
        self._index: Dict[str, BM25Okapi] = {}
        if chunks is not None:
            self.build(chunks)

    # ------------------------------------------------------------------
    def build(self, chunks: Sequence[Dict]) -> "BM25Retriever":
        for c in chunks:
            self._by_doc.setdefault(c["document_id"], []).append(c)
        for doc_id, doc_chunks in self._by_doc.items():
            tokenized = [tokenize(c["text"]) for c in doc_chunks]
            # BM25Okapi requires at least one document.
            if any(tokenized):
                self._index[doc_id] = BM25Okapi(tokenized, k1=self.k1, b=self.b)
        logger.info(
            "BM25 index built for %d documents (%d chunks)",
            len(self._index),
            sum(len(v) for v in self._by_doc.values()),
        )
        return self

    # ------------------------------------------------------------------
    @property
    def document_ids(self) -> List[str]:
        return sorted(self._by_doc)

    def chunks_for(self, document_id: str) -> List[Dict]:
        return self._by_doc.get(document_id, [])

    def search(
        self,
        query: str,
        document_id: str,
        top_k: int = config.TOP_K,
    ) -> List[Dict]:
        """Return ``[{chunk, score, rank}, ...]`` restricted to one document."""
        index = self._index.get(document_id)
        if index is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = index.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        out = []
        for rank, i in enumerate(order[:top_k]):
            if scores[i] <= 0:
                break
            out.append(
                {
                    "chunk": self._by_doc[document_id][i],
                    "score": float(scores[i]),
                    "rank": rank,
                }
            )
        return out

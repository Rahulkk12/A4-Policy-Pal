"""BM25 keyword retrieval (rank-bm25) with per-document indexes.

Per-document indexes make document isolation structural rather than a filter:
when the user selects the RBI KYC directions, no other PDF can ever enter the
candidate set.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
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
        self._df: Dict[str, Counter] = {}
        self._n_docs: Dict[str, int] = {}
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
            # Document frequencies recorded here (rather than read back from
            # rank_bm25, which does not expose them) for IDF weighting.
            df: Counter = Counter()
            for tokens in tokenized:
                df.update(set(tokens))
            self._df[doc_id] = df
            self._n_docs[doc_id] = len(tokenized)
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

    def idf(self, token: str, document_id: str) -> float:
        """BM25 inverse document frequency of ``token`` inside one document.

        Used by the extractive selector to weight rare, distinctive question
        terms (``benami``, ``withdrawals``) far above ubiquitous ones
        (``account``, ``bank``).
        """
        n = self._n_docs.get(document_id)
        if not n:
            return 1.0
        df = int(self._df.get(document_id, {}).get(token, 0))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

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

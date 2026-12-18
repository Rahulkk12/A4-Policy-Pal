"""BM25 keyword retrieval (rank-bm25) with per-document indexes.

Per-document indexes make document isolation structural rather than a filter:
when the user selects the RBI KYC directions, no other PDF can ever enter the
candidate set.
"""

from __future__ import annotations

import logging
import math
import re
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
        self._corpus_df: Counter = Counter()
        self._corpus_parts: set = set()
        self._all_chunks: List[Dict] = []
        self._all_index: Optional[BM25Okapi] = None
        if chunks is not None:
            self.build(chunks)

    # ------------------------------------------------------------------
    def build(self, chunks: Sequence[Dict]) -> "BM25Retriever":
        for c in chunks:
            self._all_chunks.append(c)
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
            self._corpus_df.update(df)
            # Hyphen/slash parts of compound tokens ("non-convening" ->
            # "convening") so a question naming the inner word is grounded.
            for tok in df:
                for part in re.split(r"[-/\u2010-\u2015]", tok):
                    part = part.strip()
                    if len(part) >= 3:
                        self._corpus_parts.add(part)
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
        if document_id == config.ALL_DOCUMENTS:
            return self._all_chunks
        return self._by_doc.get(document_id, [])

    def idf(self, token: str, document_id: str) -> float:
        """BM25 inverse document frequency of ``token`` inside one document.

        Used by the extractive selector to weight rare, distinctive question
        terms (``benami``, ``withdrawals``) far above ubiquitous ones
        (``account``, ``bank``).
        """
        if document_id == config.ALL_DOCUMENTS:
            n = len(self._all_chunks)
            df = int(self._corpus_df.get(token, 0))
            return math.log(1.0 + (n - df + 0.5) / (df + 0.5)) if n else 1.0
        n = self._n_docs.get(document_id)
        if not n:
            return 1.0
        df = int(self._df.get(document_id, {}).get(token, 0))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def in_corpus(self, token: str) -> bool:
        """True if ``token`` occurs in any indexed source document.

        Powers the corpus-grounding check of the evidence gate: a content
        term that appears nowhere in the corpus (``repo``, ``nifty``,
        ``bitcoin``) cannot be discussed by it, so a question built around
        such a term is not answerable from this collection.  Tolerant of
        morphology and compounding without ever matching a *prefix* (``repo``
        must not match ``report``):

        * hyphenated compounds count through their parts
          (``fee-related`` -> ``fee`` / ``related``),
        * corpus compounds expose their inner words
          (``non-convening`` grounds ``convening``),
        * ``-ing``/``-ed`` forms count through their stem
          (``deducting`` -> ``deduct``).
        """
        if int(self._corpus_df.get(token, 0)) > 0:
            return True
        if token in self._corpus_parts:
            return True
        parts = [p for p in re.split(r"[^a-z0-9]+", token) if p]
        if len(parts) > 1 and any(int(self._corpus_df.get(p, 0)) > 0 for p in parts):
            return True
        stems = set()
        if token.endswith("ing") and len(token) > 5:
            stems.add(token[:-3])
        if token.endswith("ed") and len(token) > 4:
            stems.add(token[:-2])
        return any(int(self._corpus_df.get(s, 0)) > 0 for s in stems)

    def search(
        self,
        query: str,
        document_id: str,
        top_k: int = config.TOP_K,
    ) -> List[Dict]:
        """Return ``[{chunk, score, rank}, ...]`` restricted to one document."""
        if document_id == config.ALL_DOCUMENTS:
            if self._all_index is None and self._all_chunks:
                self._all_index = BM25Okapi([tokenize(c["text"]) for c in self._all_chunks],
                                            k1=self.k1, b=self.b)
            index = self._all_index
            chunks = self._all_chunks
        else:
            index = self._index.get(document_id)
            chunks = self._by_doc.get(document_id, [])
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
                    "chunk": chunks[i],
                    "score": float(scores[i]),
                    "rank": rank,
                }
            )
        return out

"""Hybrid retrieval: BM25 + dense embeddings fused with Reciprocal Rank Fusion.

Search can cover a selected PDF or the entire indexed collection.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from src import config
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.rrf import rrf_fuse
from src.retrieval.tokenizer import normalize_text, tokenize
from src.retrieval.query_rewrite import rewrite_query
from src.retrieval.reranker import rerank

logger = logging.getLogger(__name__)

CONTENT_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "for", "on",
    "by", "be", "as", "at", "it", "this", "that", "with", "what", "which",
    "who", "when", "where", "how", "why", "does", "do", "did", "tell", "give",
    "according", "please", "explain",
    # Scaffolding of definitional questions: "How does X *define* Y?" -
    # "define" is about the act of asking, not about the document's content,
    # and its high IDF otherwise drags distinctive-term coverage down.
    "define", "defines", "defined", "definition", "mean", "means",
    "happen", "happens",
}


@dataclass
class Evidence:
    chunk: Dict
    fused_rank: int
    rrf_score: float
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    dense_rank: Optional[int] = None
    dense_score: Optional[float] = None
    source_id: str = ""
    flags: List[str] = field(default_factory=list)

    @property
    def page_number(self) -> int:
        return int(self.chunk.get("page_number", 0))

    @property
    def content_type(self) -> str:
        return self.chunk.get("content_type", "text")

    def to_dict(self) -> Dict:
        return {
            "source_id": self.source_id,
            "fused_rank": self.fused_rank,
            "rrf_score": round(self.rrf_score, 6),
            "bm25_rank": self.bm25_rank,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score else None,
            "dense_rank": self.dense_rank,
            "dense_score": round(self.dense_score, 4) if self.dense_score else None,
            "flags": self.flags,
            "chunk": self.chunk,
        }


@dataclass
class RetrievalResult:
    query: str
    document_id: str
    evidence: List[Evidence]
    diagnostics: Dict

    @property
    def sufficient(self) -> bool:
        return bool(self.diagnostics.get("sufficient", False))


def content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in CONTENT_STOP]


def lexical_coverage(query: str, text: str) -> float:
    """Fraction of query content tokens appearing in ``text``."""
    q = content_tokens(query)
    if not q:
        return 0.0
    blob = set(tokenize(text))
    hit = sum(1 for t in q if t in blob)
    return hit / len(q)


def idf_coverage(
    query: str, matched: Iterable[str], idf_fn: Optional[Callable[[str], float]]
) -> float:
    """IDF-weighted share of the question's terms present in the evidence.

    Plain token coverage treats ``account`` and ``cryptocurrency`` alike, so a
    question about GST "passes" because the word *rate* shows up.  Weighting by
    inverse document frequency makes the rare, decisive terms dominate: if the
    document never mentions the thing that was asked about, coverage collapses
    even though a dense encoder still finds semantically similar prose.
    """
    terms = set(content_tokens(query))
    if not terms or idf_fn is None:
        return 1.0 if not terms else 0.0
    total = sum(idf_fn(t) for t in terms)
    if total <= 0:
        return 1.0
    hit = sum(idf_fn(t) for t in (terms & set(matched)))
    return hit / total


class HybridRetriever:
    def __init__(
        self,
        bm25: Optional[BM25Retriever] = None,
        dense: Optional[DenseRetriever] = None,
        top_k: int = config.TOP_K,
        evidence_k: int = config.EVIDENCE_TOP_K,
        rrf_k: int = config.RRF_K,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.top_k = top_k
        self.evidence_k = evidence_k
        self.rrf_k = rrf_k

    # ------------------------------------------------------------------
    def _lex_only(self, query: str, document_id: str) -> List[Evidence]:
        """Fallback used by the BM25 baseline."""
        hits = self.bm25.search(query, document_id, self.top_k)
        out = []
        for rank, h in enumerate(hits):
            out.append(
                Evidence(
                    chunk=h["chunk"],
                    fused_rank=rank,
                    rrf_score=h["score"],
                    bm25_rank=rank,
                    bm25_score=h["score"],
                    source_id=f"S{rank+1}",
                )
            )
        return out

    def _dense_only(self, query: str, document_id: str) -> List[Evidence]:
        hits = self.dense.search(query, document_id, self.top_k)
        out = []
        for rank, h in enumerate(hits):
            out.append(
                Evidence(
                    chunk=h["chunk"],
                    fused_rank=rank,
                    rrf_score=h["score"],
                    dense_rank=rank,
                    dense_score=h["score"],
                    source_id=f"S{rank+1}",
                )
            )
        return out

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        document_id: str,
        mode: str = "hybrid",
    ) -> RetrievalResult:
        """Run retrieval.

        ``mode``: ``hybrid`` | ``bm25`` | ``dense``
        """
        if not (query or "").strip():
            return RetrievalResult(
                query=query,
                document_id=document_id,
                evidence=[],
                diagnostics={
                    "mode": mode,
                    "document_id": document_id,
                    "candidates": 0,
                    "max_dense": 0.0,
                    "max_bm25": 0.0,
                    "max_rrf": 0.0,
                    "coverage": 0.0,
                    "idf_coverage": 0.0,
                    "matched_tokens": 0,
                    "content_tokens": 0,
                    "table_evidence": False,
                    "failed_checks": ["empty_query"],
                    "sufficient": False,
                    "reason": "empty_question",
                },
            )
        if mode == "bm25":
            evidence = self._lex_only(query, document_id)
        elif mode == "dense":
            evidence = self._dense_only(query, document_id)
        else:
            evidence = self._hybrid(query, document_id)
        diagnostics = self._diagnostics(query, document_id, evidence, mode)
        if mode == "hybrid" and config.RETRIEVAL_RETRY and not diagnostics.get("sufficient"):
            rewritten = rewrite_query(query)
            if rewritten != query:
                retry_evidence = self._hybrid(rewritten, document_id)
                retry_diag = self._diagnostics(rewritten, document_id, retry_evidence, mode)
                if retry_diag.get("sufficient"):
                    evidence = retry_evidence
                    diagnostics = {
                        **retry_diag,
                        "retry_used": True,
                        "retrieval_query": rewritten,
                        "original_failed_checks": diagnostics.get("failed_checks", []),
                    }
        return RetrievalResult(
            query=query,
            document_id=document_id,
            evidence=evidence,
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _definition_weights(chunks: Iterable[Dict]) -> Optional[Dict[str, float]]:
        """RRF multipliers for chunks in a Definitions section (config-gated).

        Returns ``None`` when the boost is disabled so fusion behaves exactly
        as before (default config; baseline bm25/dense variants never fuse).
        """
        boost = config.DEFINITIONAL_SECTION_BOOST
        if boost == 1.0:
            return None
        weights: Dict[str, float] = {}
        for c in chunks:
            cid = c.get("chunk_id")
            if cid is None or cid in weights:
                continue
            section = str(c.get("section") or "")
            weights[cid] = (
                float(boost) if re.search(r"\bdefin", section, re.I) else 1.0
            )
        return weights

    def _hybrid(self, query: str, document_id: str) -> List[Evidence]:
        bm25_hits = self.bm25.search(query, document_id, self.top_k)
        dense_hits = (
            self.dense.search(query, document_id, self.top_k)
            if self.dense is not None
            else []
        )
        ranked = {
            "bm25": [h["chunk"]["chunk_id"] for h in bm25_hits],
            "dense": [h["chunk"]["chunk_id"] for h in dense_hits],
        }
        fused = rrf_fuse(
            ranked,
            k=self.rrf_k,
            top_n=max(self.evidence_k, self.top_k * 2) if config.RERANK_ENABLED else self.evidence_k,
            weights=self._definition_weights(
                [h["chunk"] for h in bm25_hits] + [h["chunk"] for h in dense_hits]
            ),
        )
        by_id = {h["chunk"]["chunk_id"]: h for h in bm25_hits}
        by_id.update({h["chunk"]["chunk_id"]: h for h in dense_hits})

        evidence: List[Evidence] = []
        for rank, (cid, score, ranks) in enumerate(fused):
            hit = by_id.get(cid, {})
            chunk = hit.get("chunk")
            if chunk is None:
                # dense-only hit
                for h in dense_hits:
                    if h["chunk"]["chunk_id"] == cid:
                        chunk = h["chunk"]
                        break
            if chunk is None:
                continue
            ev = Evidence(
                chunk=chunk,
                fused_rank=rank,
                rrf_score=score,
                bm25_rank=ranks.get("bm25"),
                bm25_score=None,  # filled in below when the chunk has a BM25 hit
                dense_rank=ranks.get("dense"),
                dense_score=None,
                source_id=f"S{rank+1}",
            )
            if ev.bm25_rank is not None:
                for h in bm25_hits:
                    if h["chunk"]["chunk_id"] == cid:
                        ev.bm25_score = h["score"]
                        break
            if ev.dense_rank is not None:
                for h in dense_hits:
                    if h["chunk"]["chunk_id"] == cid:
                        ev.dense_score = h["score"]
                        break
            evidence.append(ev)

        if config.RERANK_ENABLED and self.bm25 is not None:
            evidence = rerank(
                content_tokens(query), evidence, lambda t: self.bm25.idf(t, document_id)
            )

        # Definitional re-rank: when the question explicitly asks how the
        # document *defines* a term, the definition sentence wins even if
        # BM25/dense ranked the (long, boilerplate-heavy) chunk low.
        from src.retrieval.definitions import definitional_subject, defines_term

        subject = definitional_subject(query)
        if subject and evidence:
            defines = [
                defines_term(e.chunk.get("text", ""), subject) for e in evidence
            ]
            # The definition chunk can sit outside both rankers' top-K (the
            # sentence is short and boilerplate-heavy), so if no candidate
            # defines the term, look the definition up directly in the
            # document and inject it - a definitional question is a promise
            # that the definition exists in this document.
            if not any(defines) and document_id != config.ALL_DOCUMENTS:
                for chunk in self.bm25.chunks_for(document_id):
                    if defines_term(chunk.get("text", ""), subject):
                        injected = Evidence(
                            chunk=chunk,
                            fused_rank=len(evidence),
                            rrf_score=0.0,
                            bm25_rank=None,
                            bm25_score=None,
                            dense_rank=None,
                            dense_score=None,
                            source_id="",
                        )
                        injected.flags.append("definitional")
                        evidence.insert(0, injected)
                        defines.insert(0, True)
                        break
            if any(defines):
                for e, d in zip(evidence, defines):
                    if d and "definitional" not in e.flags:
                        e.flags.append("definitional")
                evidence = (
                    [e for e, d in zip(evidence, defines) if d]
                    + [e for e, d in zip(evidence, defines) if not d]
                )
                for i, e in enumerate(evidence):
                    e.fused_rank = i
                    e.source_id = f"S{i+1}"
        if document_id == config.ALL_DOCUMENTS:
            counts = {}
            primary, remaining = [], []
            for ev in evidence:
                doc = ev.chunk["document_id"]
                if counts.get(doc, 0) < max(1, self.evidence_k // 2):
                    primary.append(ev)
                    counts[doc] = counts.get(doc, 0) + 1
                else:
                    remaining.append(ev)
            evidence = primary + remaining
        evidence = evidence[: self.evidence_k]
        evidence = self._include_continuations(evidence, document_id)
        for i, ev in enumerate(evidence):
            ev.fused_rank = i
            ev.source_id = f"S{i+1}"
        return evidence

    def _include_continuations(self, evidence: List[Evidence], document_id: str) -> List[Evidence]:
        """Include up to two following chunks when a passage ends mid-clause."""
        if self.bm25 is None or self.evidence_k < 3:
            return evidence
        chunks = self.bm25.chunks_for(document_id)
        positions = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        seen = {e.chunk["chunk_id"] for e in evidence}
        extra = []
        for ev in evidence[:4]:
            text = ev.chunk.get("text", "").strip()
            pos = positions.get(ev.chunk["chunk_id"])
            if (ev.content_type != "text" or not text or text[-1] in ".!?;"
                    or pos is None or pos + 1 >= len(chunks)):
                continue
            following = chunks[pos + 1]
            if (following["chunk_id"] in seen or following.get("content_type") != "text"
                    or following.get("document_id") != ev.chunk.get("document_id")
                    or following.get("section") != ev.chunk.get("section")
                    or int(following.get("page_number", 0)) > ev.page_number + 1):
                continue
            extra.append(Evidence(chunk=following, fused_rank=0, rrf_score=0.0,
                                  flags=["continuation"]))
            seen.add(following["chunk_id"])
            if len(extra) == 2:
                break
        return evidence[: self.evidence_k - len(extra)] + extra if extra else evidence

    # ------------------------------------------------------------------
    def _diagnostics(
        self,
        query: str,
        document_id: str,
        evidence: List[Evidence],
        mode: str,
    ) -> Dict:
        gate = config.EVIDENCE_GATE
        if not evidence:
            return {
                "mode": mode,
                "document_id": document_id,
                "candidates": 0,
                "max_dense": 0.0,
                "max_bm25": 0.0,
                "max_rrf": 0.0,
                "coverage": 0.0,
                "idf_coverage": 0.0,
                "table_evidence": False,
                "sufficient": False,
                "reason": "no_candidates",
            }
        max_dense = max((e.dense_score or 0.0) for e in evidence)
        max_bm25 = max((e.bm25_score or 0.0) for e in evidence)
        max_rrf = max(e.rrf_score for e in evidence)

        # Coverage is measured over the *union* of the candidates the
        # generator actually receives (top-EVIDENCE_TOP_K): a multi-part
        # question may legitimately be answered by several passages, and a
        # decisive chunk that one ranker loved but the other missed (BM25
        # rank 0 / dense rank >24 -> fused tail) must still count.
        q_tokens = set(content_tokens(query))
        window = evidence[: self.evidence_k]
        union: set = set()
        for e in window:
            union |= set(tokenize(e.chunk["text"]))
        matched_set = {t for t in q_tokens if t in union}
        matched = len(matched_set)
        coverage = matched / len(q_tokens) if q_tokens else 0.0
        idf_fn = (
            (lambda t, _d=document_id: self.bm25.idf(t, _d))
            if self.bm25 is not None
            else None
        )
        idf_cov = idf_coverage(query, matched_set, idf_fn)
        min_hits = 2 if len(q_tokens) >= 2 else (1 if q_tokens else 0)
        table_evidence = any(e.content_type == "table" for e in window)

        # Corpus grounding: a content term found in none of the indexed PDFs
        # cannot be discussed by them (``repo``, ``nifty``, ``bitcoin``).
        # Measured on dev: every answerable question is grounded, the
        # off-corpus unanswerables are not; gold shows 0 false refusals.
        grounded = (
            all(self.bm25.in_corpus(t) for t in q_tokens)
            if self.bm25 is not None and q_tokens
            else True
        )
        oov_terms = (
            sorted(t for t in q_tokens if not self.bm25.in_corpus(t))
            if self.bm25 is not None
            else []
        )

        strong_dense = max_dense >= gate["strong_dense_cosine"]
        lexical_strong = matched >= min_hits and coverage >= gate["min_coverage"]
        # Necessary for *every* mode: dense similarity alone can never tell
        # "the document does not contain this" from "similar wording exists".
        distinctive = idf_cov >= gate["min_idf_coverage"]

        checks = {
            "semantic": strong_dense if mode in ("hybrid", "dense") else False,
            "lexical": lexical_strong,
            "distinctive": distinctive,
            "grounded": grounded,
            "bm25": max_bm25 > 0 if mode in ("hybrid", "bm25") else True,
            "rrf": max_rrf >= gate["min_rrf"] if mode == "hybrid" else True,
        }
        # Either a strong semantic match or strong lexical coverage is enough;
        # requiring both would refuse every paraphrased question.  The
        # distinctive-term check is ANDed in: without it, an off-topic question
        # gets answered with merely adjacent prose.  Grounding is ANDed in for
        # the same reason: no amount of evidence in *other* documents can
        # answer a question about a term this corpus never mentions.
        sufficient = (checks["semantic"] or checks["lexical"]) and checks["distinctive"]
        sufficient = sufficient and checks["grounded"]
        if mode == "hybrid":
            sufficient = sufficient and checks["rrf"]
        if mode == "bm25":
            sufficient = (
                lexical_strong and checks["distinctive"] and checks["grounded"]
            )

        failed = [k for k, v in checks.items() if not v]
        return {
            "mode": mode,
            "document_id": document_id,
            "candidates": len(evidence),
            "max_dense": round(max_dense, 4),
            "max_bm25": round(max_bm25, 4),
            "max_rrf": round(max_rrf, 5),
            "coverage": round(coverage, 4),
            "idf_coverage": round(idf_cov, 4),
            "matched_tokens": matched,
            "content_tokens": len(q_tokens),
            "oov_terms": oov_terms,
            "table_evidence": table_evidence,
            "failed_checks": failed,
            "sufficient": bool(sufficient),
            "reason": "ok" if sufficient else "insufficient_evidence",
        }

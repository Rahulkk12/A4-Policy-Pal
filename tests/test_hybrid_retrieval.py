"""Hybrid retrieval, RRF fusion and document isolation tests."""

from __future__ import annotations

import pytest

from src import config
from src.pipeline import get_pipeline, load_jsonl
from src.retrieval.rrf import rrf_fuse

pytestmark = pytest.mark.skipif(
    not (config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()),
    reason="corpus / index not built",
)


@pytest.fixture(scope="module")
def hybrid():
    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    return pipe.retriever


def test_rrf_fusion_prefers_agreement() -> None:
    ranked = {"bm25": ["a", "b", "c"], "dense": ["b", "a", "d"]}
    fused = rrf_fuse(ranked, k=60)
    ids = [f[0] for f in fused]
    # 'b' and 'a' appear in both lists, so they must outrank 'c' and 'd'.
    assert set(ids[:2]) == {"a", "b"}
    assert ids.index("b") < ids.index("c")
    scores = [f[1] for f in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_is_deterministic() -> None:
    ranked = {"bm25": ["x", "y"], "dense": ["y", "x"]}
    assert rrf_fuse(ranked) == rrf_fuse(ranked)


def test_rrf_never_double_counts_a_retriever() -> None:
    ranked = {"bm25": ["a", "a", "b"]}
    fused = dict((c, s) for c, s, _ in rrf_fuse(ranked))
    assert abs(fused["a"] - 1 / 60) < 1e-9


def test_hybrid_returns_fused_diagnostics(hybrid) -> None:
    res = hybrid.search("Who is a beneficial owner of a partnership firm?", "rbi_kyc")
    assert res.evidence, "hybrid returned no evidence"
    top = res.evidence[0]
    assert top.source_id == "S1"
    assert top.chunk["document_id"] == "rbi_kyc"
    assert top.rrf_score > 0
    diag = res.diagnostics
    assert diag["candidates"] >= 1
    assert "coverage" in diag and "max_dense" in diag and "max_bm25" in diag


def test_hybrid_table_question_reaches_table_chunk(hybrid) -> None:
    res = hybrid.search(
        "What is the customer's liability when fraud is reported within three working days?",
        "rbi_rbc",
    )
    assert res.evidence
    types = [e.content_type for e in res.evidence[:5]]
    assert "table" in types, f"no table chunk in top-5: {types}"


def test_hybrid_beats_single_retriever_on_mixed_query(hybrid) -> None:
    """Hybrid should keep both an exact-phrase hit and a semantic hit."""
    res = hybrid.search("Know Your Customer customer acceptance policy", "rbi_kyc")
    assert res.evidence
    ranks = [e.bm25_rank for e in res.evidence]
    assert any(r is not None for r in ranks), "BM25 contributed nothing"
    assert any(e.dense_rank is not None for e in res.evidence), "dense contributed nothing"


def test_document_isolation_all_documents(hybrid) -> None:
    for spec in config.DOCUMENTS:
        res = hybrid.search("requirements and compliance obligations", spec.document_id)
        for ev in res.evidence:
            assert ev.chunk["document_id"] == spec.document_id, (
                f"evidence from {ev.chunk['document_id']} leaked into {spec.document_id}"
            )


def test_empty_question_returns_no_evidence(hybrid) -> None:
    res = hybrid.search("", "rbi_kyc")
    assert res.evidence == []
    assert res.diagnostics["sufficient"] is False

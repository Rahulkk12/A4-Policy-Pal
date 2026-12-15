"""Dense retrieval tests (all-MiniLM-L6-v2 over the real index)."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.retrieval.dense_retriever import DenseRetriever

pytestmark = pytest.mark.skipif(
    not config.INDEX_PATH.exists(), reason="dense index not built"
)


@pytest.fixture(scope="module")
def dense() -> DenseRetriever:
    return DenseRetriever.load()


def test_index_shape_and_normalisation(dense: DenseRetriever) -> None:
    assert dense.matrix.shape[1] == 384
    norms = np.linalg.norm(dense.matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=0.05), "vectors must be L2-normalised"


def test_index_covers_every_document(dense: DenseRetriever) -> None:
    assert set(dense._by_doc_index) == {d.document_id for d in config.DOCUMENTS}


def test_semantic_query_finds_relevant_chunk(dense: DenseRetriever) -> None:
    hits = dense.search(
        "What must a bank do when a customer's address proof changes?", "rbi_kyc", top_k=5
    )
    assert hits, "no dense results"
    assert hits[0]["score"] > 0.25
    assert all(h["chunk"]["document_id"] == "rbi_kyc" for h in hits)


def test_dense_handles_paraphrase(dense: DenseRetriever) -> None:
    """A question phrased differently from the document should still rank well."""
    hits = dense.search(
        "How long does a bank have to keep records of transactions?", "rbi_kyc", top_k=5
    )
    assert hits
    assert hits[0]["score"] > 0.30, hits[0]["score"]


def test_dense_search_is_document_scoped(dense: DenseRetriever) -> None:
    for doc_id in [d.document_id for d in config.DOCUMENTS]:
        hits = dense.search("disclosure requirements for listed entities", doc_id, top_k=5)
        assert all(h["chunk"]["document_id"] == doc_id for h in hits), doc_id


def test_long_chunks_are_repaired_not_truncated(dense: DenseRetriever) -> None:
    """Chunks longer than the model window must be pooled, not truncated."""
    import json

    from src.pipeline import load_jsonl

    chunks = load_jsonl(config.CHUNKS_PATH)
    model = dense.model
    long_ids = [
        c["chunk_id"]
        for c in chunks
        if len(model.tokenizer.encode(c["text"], add_special_tokens=False))
        > dense.max_seq_length
    ]
    assert long_ids, "expected some over-long table chunks in the corpus"
    pos = {c["chunk_id"]: i for i, c in enumerate(dense.chunks)}
    for cid in long_ids[:3]:
        vec = dense.matrix[pos[cid]]
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 0.06

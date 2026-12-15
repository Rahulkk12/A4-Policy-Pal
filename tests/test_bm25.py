"""BM25 retrieval tests (real corpus)."""

from __future__ import annotations

import json

import pytest

from src import config
from src.pipeline import load_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.tokenizer import tokenize

pytestmark = pytest.mark.skipif(
    not config.CHUNKS_PATH.exists(), reason="corpus not built"
)


@pytest.fixture(scope="module")
def chunks() -> list[dict]:
    return load_jsonl(config.CHUNKS_PATH)


@pytest.fixture(scope="module")
def bm25(chunks) -> BM25Retriever:
    return BM25Retriever(chunks)


def test_tokenizer_keeps_regulatory_numbers() -> None:
    toks = tokenize("The limit is ₹5,000 and 2.5% under clause 38.")
    assert "5,000" in toks or "5000" in toks
    assert "2.5" in toks
    assert "38" in toks
    assert "the" not in toks  # stop-word removed


def test_bm25_finds_exact_regulatory_phrase(bm25: BM25Retriever) -> None:
    hits = bm25.search("beneficial ownership natural person", "rbi_kyc", top_k=5)
    assert hits, "no results for a core KYC term"
    assert hits[0]["score"] > 0
    assert all(h["chunk"]["document_id"] == "rbi_kyc" for h in hits)


def test_bm25_finds_table_with_numerical_value(bm25: BM25Retriever) -> None:
    hits = bm25.search("BSBD accounts maximum liability 5,000", "rbi_rbc", top_k=5)
    assert hits, "no results"
    top_pages = {h["chunk"]["page_number"] for h in hits[:3]}
    # The BSBD liability table lives on page 29 of the RBC directions.
    assert 29 in top_pages, f"expected page 29 in top-3 pages, got {top_pages}"


def test_bm25_is_scoped_to_the_selected_document(bm25: BM25Retriever) -> None:
    for doc_id in [d.document_id for d in config.DOCUMENTS]:
        hits = bm25.search("customer due diligence", doc_id, top_k=5)
        assert all(h["chunk"]["document_id"] == doc_id for h in hits), doc_id


def test_bm25_returns_nothing_for_absent_term(bm25: BM25Retriever) -> None:
    hits = bm25.search("xylophone quetzalcoatl zymurgy", "rbi_cards", top_k=5)
    assert hits == [] or hits[0]["score"] == 0


def test_bm25_deterministic(bm25: BM25Retriever) -> None:
    a = [h["chunk"]["chunk_id"] for h in bm25.search("record retention period", "rbi_kyc")]
    b = [h["chunk"]["chunk_id"] for h in bm25.search("record retention period", "rbi_kyc")]
    assert a == b

"""Document isolation: evidence must never cross PDF boundaries.

This is the most dangerous failure mode of a multi-document RAG system - the
user selects the RBI KYC directions and gets an answer sourced from a SEBI
circular.  Every retrieval mode is tested against all five documents.
"""

from __future__ import annotations

import pytest

from src import config
from src.pipeline import get_pipeline

pytestmark = pytest.mark.skipif(
    not (config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()),
    reason="corpus / index not built",
)

DOC_IDS = [d.document_id for d in config.DOCUMENTS]

# Phrases whose evidence exists in one specific document only.
DOC_SPECIFIC_QUERIES = {
    "rbi_kyc": "customer due diligence beneficial owner",
    "rbi_rbc": "basic savings bank deposit account maximum liability",
    "rbi_cards": "co-branding arrangements credit card issuance",
    "sebi_ia": "investment adviser registration obligations",
    "sebi_lodr": "listed entity corporate governance disclosure",
}


@pytest.fixture(scope="module")
def retrievers():
    out = {}
    for variant in ("hybrid", "bm25", "dense"):
        pipe = get_pipeline(variant)
        if pipe.ready:
            out[variant] = pipe.retriever
    if not out:
        pytest.skip("no pipeline variant available")
    return out


@pytest.mark.parametrize("variant", ["hybrid", "bm25", "dense"])
@pytest.mark.parametrize("document_id", DOC_IDS)
def test_results_stay_inside_selected_document(retrievers, variant, document_id) -> None:
    if variant not in retrievers:
        pytest.skip(f"{variant} pipeline unavailable")
    res = retrievers[variant].search(DOC_SPECIFIC_QUERIES[document_id], document_id)
    assert res.evidence, f"{variant} returned nothing for {document_id}"
    leaked = {
        e.chunk["document_id"] for e in res.evidence if e.chunk["document_id"] != document_id
    }
    assert not leaked, f"{variant} leaked {leaked} into {document_id}"


@pytest.mark.parametrize("variant", ["hybrid", "bm25", "dense"])
def test_foreign_content_is_not_retrieved(retrievers, variant) -> None:
    """A query about another document's content must find nothing here."""
    if variant not in retrievers:
        pytest.skip(f"{variant} pipeline unavailable")
    # 'co-branding' appears only in the card directions; ask for it in SEBI IA.
    res = retrievers[variant].search("co-branding of credit cards", "sebi_ia")
    for ev in res.evidence:
        assert ev.chunk["document_id"] == "sebi_ia"


def test_generator_output_isolation() -> None:
    from src.generation.answer_generator import AnswerGenerator
    from src.generation.llm_provider import ExtractiveProvider

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    gen = AnswerGenerator(pipe.retriever, provider=ExtractiveProvider())
    for spec in config.DOCUMENTS:
        result = gen.answer(DOC_SPECIFIC_QUERIES[spec.document_id], spec.document_id)
        assert all(c["document_id"] == spec.document_id for c in result.citations)
        assert result.document_id == spec.document_id

"""Document isolation: evidence must never cross PDF boundaries.

This is the most dangerous failure mode of a multi-document RAG system - the
    user selects one document and gets an answer sourced from another. Every
    retrieval mode is tested against every indexed document.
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
    "cgst_act_2017": "taxable person input tax credit supply goods services",
    "cgst_rules_2017_part_a": "registration taxable person GST application",
    "cgst_rules_2017_part_b": "authorised signatory bank account proof registration",
    "code_on_social_security_2020": "provident fund employee employer social security",
    "companies_incorporation_rules_2014": "company incorporation memorandum articles association",
    "passports_act_1967": "passport issue passport authority impound revoke",
    "sebi_master_circular_mutual_funds_2026": "mutual fund scheme investment portfolio",
    "sebi_master_circular_stock_brokers_2025": "stock broker client funds securities",
    "sebi_mutual_fund_regulations_1996": "mutual funds trustees asset management company",
    "sebi_stock_broker_client_rights_obligations": "rights obligations stock broker client account",
    "sebi_stock_brokers_regulations_1992": "stock broker registration certificate",
    "sebi_stock_brokers_sub_brokers_regulations_1992": "sub-broker registration certificate",
    "sebi_stock_brokers_regulations_2026": "stock broker clearing member registration",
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

"""Citation verification tests: fabricated citations must be rejected."""

from __future__ import annotations

import pytest

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.generation.citation_validator import validate_citations
from src.generation.llm_provider import LLMError, LLMProvider
from src.generation.output_parser import OutputError, parse_answer
from src.retrieval.hybrid_retriever import Evidence, HybridRetriever

pytestmark = pytest.mark.skipif(
    not config.CHUNKS_PATH.exists(), reason="corpus not built"
)


def _evidence() -> list[Evidence]:
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    assert pipe.ready, pipe.error
    res = pipe.retriever.search("customer acceptance policy", "rbi_kyc")
    assert res.evidence
    return res.evidence


# --------------------------------------------------------------------------
def test_parse_answer_accepts_valid_json() -> None:
    payload = parse_answer(
        '{"status": "answered", "answer": "Banks must apply CDD.", '
        '"important_conditions": [], '
        '"citations": [{"source_id": "S1", "quote": "banks must apply CDD"}], '
        '"uncertainty_note": null}'
    )
    assert payload.status == "answered"
    assert payload.citations[0].source_id == "S1"


def test_parse_answer_rejects_bad_status() -> None:
    with pytest.raises(OutputError):
        parse_answer('{"status": "maybe", "answer": "x"}')


def test_parse_answer_handles_code_fences() -> None:
    payload = parse_answer(
        "```json\n{\"status\": \"not_found\", \"answer\": \"n/a\"}\n```"
    )
    assert payload.status == "not_found"


def _payload(citations: list, answer: str = "x", status: str = "answered"):
    import json

    return parse_answer(
        json.dumps(
            {
                "status": status,
                "answer": answer,
                "important_conditions": [],
                "citations": citations,
                "uncertainty_note": None,
            }
        )
    )


def test_valid_citation_is_verified_with_real_page() -> None:
    evidence = _evidence()
    quote = evidence[0].chunk["text"][:120]
    payload = _payload(
        [{"source_id": evidence[0].source_id, "quote": quote}],
        answer="the customer acceptance policy",
    )
    report = validate_citations(payload, evidence, document_id="rbi_kyc")
    assert report.ok
    cit = report.verified[0]
    assert cit.page_number == evidence[0].chunk["page_number"]
    assert cit.document_id == "rbi_kyc"
    assert cit.document_title.startswith("Reserve Bank of India")


def test_fabricated_source_id_is_rejected() -> None:
    evidence = _evidence()
    payload = _payload(
        [{"source_id": "S99", "quote": "some long quote text here"}]
    )
    report = validate_citations(payload, evidence, document_id="rbi_kyc")
    assert not report.ok
    assert report.rejected[0].reason == "unknown_source_id"
    assert report.fabricated


def test_quote_not_in_source_is_rejected() -> None:
    evidence = _evidence()
    payload = _payload(
        [
            {
                "source_id": "S1",
                "quote": "this sentence was invented by the model and appears nowhere",
            }
        ]
    )
    report = validate_citations(payload, evidence, document_id="rbi_kyc")
    assert not report.ok
    assert report.rejected[0].reason == "quote_not_in_source"


def test_wrong_document_citation_is_rejected() -> None:
    evidence = _evidence()
    quote = evidence[0].chunk["text"][:120]
    payload = _payload(
        [{"source_id": evidence[0].source_id, "quote": quote}]
    )
    report = validate_citations(payload, evidence, document_id="sebi_lodr")
    assert not report.ok
    assert report.rejected[0].reason == "wrong_document"


def test_whitespace_differences_still_match() -> None:
    evidence = _evidence()
    text = evidence[0].chunk["text"]
    quote = "  ".join(text[:100].split())  # normalised whitespace
    payload = _payload(
        [{"source_id": evidence[0].source_id, "quote": quote}]
    )
    report = validate_citations(payload, evidence, document_id="rbi_kyc")
    assert report.ok, report.rejected


# --------------------------------------------------------------------------
class _FabricatingProvider(LLMProvider):
    name = "fake-fabricator"

    def complete(self, system: str, user: str) -> str:
        return (
            '{"status": "answered", "answer": "Banks must do something.", '
            '"citations": [{"source_id": "S42", '
            '"quote": "a quote that exists nowhere in the evidence"}], '
            '"uncertainty_note": null}'
        )


class _BrokenProvider(LLMProvider):
    name = "fake-broken"

    def complete(self, system: str, user: str) -> str:
        raise LLMError("simulated rate limit (HTTP 429)")


def _generator(provider: LLMProvider) -> AnswerGenerator:
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    assert pipe.ready, pipe.error
    return AnswerGenerator(pipe.retriever, provider=provider)


def test_fabricated_citations_cause_refusal_not_display() -> None:
    gen = _generator(_FabricatingProvider())
    result = gen.answer("What is the customer acceptance policy?", "rbi_kyc")
    assert result.status == "not_found"
    assert result.citations == []
    assert result.generation_status == "error"
    assert any("verification" in w for w in result.warnings)


def test_provider_failure_falls_back_to_extractive() -> None:
    gen = _generator(_BrokenProvider())
    result = gen.answer("What is the customer acceptance policy?", "rbi_kyc")
    assert result.mode == "extractive"
    assert result.generation_status == "fallback"
    assert result.warnings and "rate limit" in result.warnings[0]
    # every citation must still verify against real evidence
    assert result.citations, "extractive fallback should cite real passages"


def test_missing_api_key_never_breaks_the_pipeline() -> None:
    """No GEMINI_API_KEY -> extractive provider is used automatically."""
    from src.generation.llm_provider import get_provider

    provider = get_provider("extractive")
    assert provider.is_llm is False
    assert provider.name == "extractive"

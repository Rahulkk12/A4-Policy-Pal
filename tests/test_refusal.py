"""Refusal behaviour tests: refuse when evidence is missing, answer when it is there."""

from __future__ import annotations

import pytest

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_provider import ExtractiveProvider

pytestmark = pytest.mark.skipif(
    not (config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()),
    reason="corpus / index not built",
)


@pytest.fixture(scope="module")
def gen() -> AnswerGenerator:
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    return AnswerGenerator(pipe.retriever, provider=ExtractiveProvider())


def test_unrelated_question_is_refused(gen: AnswerGenerator) -> None:
    result = gen.answer("What is the capital of France?", "rbi_kyc")
    assert result.status == "not_found"
    assert result.citations == []
    assert result.gate["sufficient"] is False


def test_future_deadline_not_in_document_is_refused(gen: AnswerGenerator) -> None:
    # The KYC directions do not state a 2030 deadline for anything.
    result = gen.answer(
        "By which date in 2030 must banks complete the biometric rollout?",
        "rbi_kyc",
    )
    assert result.status == "not_found"


def test_answerable_question_is_not_refused(gen: AnswerGenerator) -> None:
    result = gen.answer(
        "What are the four key elements of the KYC policy?", "rbi_kyc"
    )
    assert result.status == "answered", result.payload
    assert result.citations, "an answered result must carry verified citations"
    assert all(c["page_number"] >= 1 for c in result.citations)


def test_table_question_is_answered_with_table_evidence(gen: AnswerGenerator) -> None:
    result = gen.answer(
        "What is the maximum liability on a BSBD account?",
        "rbi_rbc",
    )
    assert result.status == "answered", result.payload
    assert any(c["content_type"] == "table" for c in result.citations), (
        [c["content_type"] for c in result.citations]
    )


def test_empty_question_is_refused(gen: AnswerGenerator) -> None:
    result = gen.answer("   ", "rbi_kyc")
    assert result.status == "not_found"
    assert result.diagnostics.get("reason") == "empty_question"


def test_very_long_question_is_handled(gen: AnswerGenerator) -> None:
    long_q = "Explain the customer due diligence requirements in full. " * 80
    result = gen.answer(long_q, "rbi_kyc")
    assert result.status in {"answered", "not_found"}
    assert isinstance(result.citations, list)


def test_refusal_never_contains_a_citation(gen: AnswerGenerator) -> None:
    result = gen.answer("Tell me about cricket world cup winners", "sebi_ia")
    assert result.status == "not_found"
    assert result.payload["citations"] == []


def test_answer_cites_only_the_selected_document(gen: AnswerGenerator) -> None:
    result = gen.answer("What is a beneficial owner?", "rbi_kyc")
    if result.status == "answered":
        assert all(c["document_id"] == "rbi_kyc" for c in result.citations)

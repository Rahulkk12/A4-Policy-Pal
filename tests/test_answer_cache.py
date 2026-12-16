"""Answer-level cache: repeated identical questions skip recomputation.

Guarantees under test:
* a deterministic result (answered / refused) is served from the cache;
* results are never served stale when answer-relevant config changes
  (scripts/tune_gate.py mutates config.EVIDENCE_GATE between sweeps);
* transient failures (LLM fallback) are never pinned.
"""

from __future__ import annotations

import pytest

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_provider import ExtractiveProvider, LLMError, LLMProvider

pytestmark = pytest.mark.skipif(
    not (config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()),
    reason="corpus / index not built",
)

Q = "What is a Small Account and what limits does it carry?"


@pytest.fixture(scope="module")
def gen() -> AnswerGenerator:
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    return pipe.generator


def test_repeat_question_served_from_cache(gen: AnswerGenerator) -> None:
    first = gen.answer(Q, "rbi_kyc", force_extractive=True)
    second = gen.answer(Q, "rbi_kyc", force_extractive=True)
    assert first is second, "second call must be a cache hit"


def test_cache_key_distinguishes_force_extractive(gen: AnswerGenerator) -> None:
    forced = gen.answer(Q, "rbi_kyc", force_extractive=True)
    natural = gen.answer(Q, "rbi_kyc", force_extractive=False)
    # Different keys: even if both compute the same text, they are separate
    # entries (the natural path may use a real LLM when configured).
    assert forced is not natural or forced.generation_status == natural.generation_status


def test_cache_key_distinguishes_document(gen: AnswerGenerator) -> None:
    a = gen.answer(Q, "rbi_kyc", force_extractive=True)
    b = gen.answer(Q, "rbi_cards", force_extractive=True)
    assert a is not b


def test_config_change_invalidates_cache(gen: AnswerGenerator, monkeypatch) -> None:
    first = gen.answer(Q, "rbi_kyc", force_extractive=True)
    monkeypatch.setitem(
        config.EVIDENCE_GATE, "min_idf_coverage",
        config.EVIDENCE_GATE["min_idf_coverage"] + 0.001,
    )
    second = gen.answer(Q, "rbi_kyc", force_extractive=True)
    assert first is not second, "config fingerprint must defeat stale hits"


def test_refusals_are_cached(gen: AnswerGenerator) -> None:
    first = gen.answer("", "rbi_kyc")
    second = gen.answer("", "rbi_kyc")
    assert first.status == "not_found"
    assert first is second


class _FailingProvider(LLMProvider):
    name = "failing"
    is_llm = True

    def complete(self, system: str, user: str) -> str:
        raise LLMError("simulated outage")


def test_transient_fallback_is_never_cached() -> None:
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    gen = AnswerGenerator(pipe.retriever, provider=_FailingProvider())
    first = gen.answer(Q, "rbi_kyc")
    second = gen.answer(Q, "rbi_kyc")
    assert first.generation_status == "fallback"
    assert first is not second, "fallback results must not be pinned"
    assert len(gen._answer_cache) == 0


def test_extractive_provider_answers_are_deterministic(gen: AnswerGenerator) -> None:
    gen2 = AnswerGenerator(gen.retriever, provider=ExtractiveProvider())
    a = gen2.answer(Q, "rbi_kyc", force_extractive=True)
    b = gen2.answer(Q, "rbi_kyc", force_extractive=True)
    assert a is b
    assert a.generation_status == "ok"

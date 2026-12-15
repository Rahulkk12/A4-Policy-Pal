"""The evaluation must be extractive-only by construction.

Protocol: every metric reported in README.md / AI_DISCLOSURE.md was measured
with the extractive fallback.  Once an LLM key exists in the environment
(``.env``), the generator would otherwise silently call the model, making
results depend on network, quota and model version.  These tests pin the
enforcement added to the evaluation runner:

* ``Pipeline.answer(..., force_extractive=True)`` never reaches the provider;
* ``run_evaluation.evaluate_variant(..., force_extractive=True)`` records
  ``generation_mode="extractive"`` and produces no ``mode="llm"`` rows.
"""

from __future__ import annotations

import json

import pytest

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.pipeline import get_pipeline

pytestmark = pytest.mark.skipif(
    not config.CHUNKS_PATH.exists(), reason="corpus not built"
)


class _WorkingLLM:
    """A provider that WOULD answer, to prove force_extractive bypasses it."""

    name = "fake-llm"
    is_llm = True

    def complete(self, system: str, user: str) -> str:
        return json.dumps(
            {
                "status": "answered",
                "answer": "LLM answer that must never appear in eval output.",
                "important_conditions": [],
                "citations": [],
                "uncertainty_note": None,
            }
        )


def test_pipeline_force_extractive_bypasses_a_working_llm() -> None:
    pipe = get_pipeline("hybrid")
    assert pipe.ready, pipe.error
    original = pipe.generator._provider
    try:
        # Inject a working LLM provider the way the generator would resolve one.
        pipe.generator._provider = _WorkingLLM()

        result = pipe.answer(
            "What does the Customer Acceptance Policy require regarding "
            "anonymous names?",
            "rbi_kyc",
            force_extractive=True,
        )
        assert result.mode == "extractive", (
            f"forced-extractive run produced mode={result.mode!r}"
        )
        assert "never appear" not in str(result.payload.get("answer", ""))

        # Without the flag the same provider is used (the product's LLM path).
        pipe.generator._provider = _WorkingLLM()
        result_llm = pipe.answer(
            "What does the Customer Acceptance Policy require regarding "
            "anonymous names?",
            "rbi_kyc",
        )
        assert result_llm.mode == "llm"
    finally:
        pipe.generator._provider = original


def test_evaluate_variant_records_extractive_mode() -> None:
    from src.evaluation.run_evaluation import evaluate_variant

    dev_path = config.DATA_DIR / "dev_questions.jsonl"
    if not dev_path.exists():
        pytest.skip("dev set missing")
    with dev_path.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh][:2]

    res = evaluate_variant("hybrid", records, force_extractive=True)
    summary = res["summary"]

    assert summary["generation_mode"] == "extractive"
    assert summary["generation_modes"].get("llm", 0) == 0, (
        f"LLM rows leaked into a forced-extractive eval: "
        f"{summary['generation_modes']}"
    )
    for row in res["rows"]:
        assert row.get("mode") in ("extractive", "refusal", "not_found", None), (
            f"unexpected mode {row.get('mode')!r} for {row['id']}"
        )


def test_generator_force_extractive_does_not_call_provider() -> None:
    """Direct generator check: provider is never consulted when forced."""
    pipe = get_pipeline("hybrid")
    assert pipe.ready, pipe.error
    gen = AnswerGenerator(pipe.retriever, provider=_WorkingLLM())
    result = gen.answer(
        "What does the Customer Acceptance Policy require regarding "
        "anonymous names?",
        "rbi_kyc",
        force_extractive=True,
    )
    assert result.mode == "extractive"
    assert result.provider == "extractive" or result.provider == "fake-llm"

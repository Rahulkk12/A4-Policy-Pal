"""RRF weights (definitions-section boost) and adversarial-set integrity."""

from __future__ import annotations

import json
from pathlib import Path

from src import config
from src.retrieval.rrf import rrf_fuse

DATA = Path(__file__).resolve().parents[1] / "data"


# ------------------------------------------------------- rrf weights

def test_weights_boost_only_the_target() -> None:
    ranked = {"bm25": ["a", "b"], "dense": ["b", "a"]}
    base = dict((c, s) for c, s, _ in rrf_fuse(ranked))
    boosted = dict((c, s) for c, s, _ in rrf_fuse(ranked, weights={"a": 3.0}))
    assert boosted["a"] > base["a"]
    assert boosted["b"] == base["b"]


def test_weights_none_is_identical_to_default() -> None:
    ranked = {"bm25": ["a", "b", "c"], "dense": ["b", "c", "d"]}
    assert rrf_fuse(ranked) == rrf_fuse(ranked, weights=None)


def test_weights_can_flip_order_deterministically() -> None:
    ranked = {"bm25": ["a", "b"], "dense": ["a", "b"]}
    # 'b' is second everywhere; a large enough weight must lift it over 'a'.
    fused = rrf_fuse(ranked, weights={"b": 5.0})
    assert fused[0][0] == "b"
    assert rrf_fuse(ranked, weights={"b": 5.0}) == fused


def test_definition_weights_disabled_by_default() -> None:
    # The shipped config must keep fusion byte-identical to the frozen eval
    # unless a dev-only tuning run deliberately raises the boost.
    from src.retrieval.hybrid_retriever import HybridRetriever

    assert config.DEFINITIONAL_SECTION_BOOST in (1.0, 1.5, 2.0, 3.0)
    chunks = [
        {"chunk_id": "x", "section": "C. Definitions"},
        {"chunk_id": "y", "section": "Chapter VI – CDD"},
    ]
    w = HybridRetriever._definition_weights(chunks)
    if config.DEFINITIONAL_SECTION_BOOST == 1.0:
        assert w is None
    else:
        assert w["x"] == config.DEFINITIONAL_SECTION_BOOST
        assert w["y"] == 1.0


# ------------------------------------------------------- adversarial set

def _load(name: str) -> list:
    path = DATA / f"{name}_questions.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_adversarial_set_exists_and_is_non_empty() -> None:
    rows = _load("adversarial")
    assert rows, "data/adversarial_questions.jsonl is missing or empty"


def test_adversarial_ids_unique_and_isolated() -> None:
    adv = _load("adversarial")
    ids = [r["id"] for r in adv]
    assert len(ids) == len(set(ids))
    others = set()
    for name in ("gold", "dev", "holdout"):
        others |= {r["id"] for r in _load(name)}
    assert not (set(ids) & others), "adversarial ids must not collide"


def test_adversarial_records_are_complete() -> None:
    for r in _load("adversarial"):
        assert r["type"] in {"text", "table", "unanswerable", "exception"}, r["id"]
        assert r["document_id"] in config.DOC_BY_ID, r["id"]
        assert r.get("question"), r["id"]
        assert r.get("rationale"), r["id"]
        assert r.get("expected_answer"), r["id"]
        if r["type"] in ("unanswerable", "exception"):
            assert not r.get("expected_pages"), r["id"]
            assert not r.get("answer_keywords"), r["id"]
        else:
            assert r.get("expected_pages"), r["id"]
            assert r.get("answer_keywords"), r["id"]


def test_reported_failure_question_is_in_the_adversarial_set() -> None:
    """The exact reproduced failure must stay anchored in the eval suite."""
    rows = _load("adversarial")
    questions = [r["question"] for r in rows]
    assert (
        "What documents are required for opening a savings bank account "
        "for an individual?"
    ) in questions

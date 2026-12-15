"""Integrity checks for the held-out question set.

The holdout exists to be an *unbiased* check on fixes made after it was
written, so these tests only validate structure and disjointness - they never
run the model.  PDF-level keyword verification lives in
``scripts/_verify_holdout.py`` (raw PDFs are gitignored, so it is run
manually, not in CI).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(name: str):
    with (DATA / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def holdout():
    return _load("holdout_questions.jsonl")


def test_holdout_size_and_types(holdout):
    assert len(holdout) >= 12, "holdout must be meaningfully sized"
    types = {r["type"] for r in holdout}
    assert types == {"text", "table", "unanswerable", "exception"}
    counts = {t: sum(1 for r in holdout if r["type"] == t) for t in types}
    assert counts["text"] >= 5
    assert counts["table"] >= 5
    assert counts["unanswerable"] >= 3
    assert counts["exception"] >= 2


def test_holdout_schema(holdout):
    required = {
        "id", "document_id", "type", "question",
        "expected_answer", "answer_keywords", "expected_pages", "rationale",
    }
    for r in holdout:
        assert required <= set(r), f"{r.get('id')}: missing fields"
        assert r["id"].startswith("holdout_")
        if r["type"] in ("text", "table"):
            assert r["answer_keywords"], f"{r['id']}: answerable without keywords"
            assert r["expected_pages"], f"{r['id']}: answerable without pages"
        else:
            assert not r["expected_pages"], f"{r['id']}: must not claim pages"


def test_holdout_disjoint_from_gold_and_dev(holdout):
    gold = _load("gold_questions.jsonl")
    dev = _load("dev_questions.jsonl")

    ids = {r["id"] for r in gold + dev}
    questions = {" ".join(r["question"].lower().split()) for r in gold + dev}

    for r in holdout:
        assert r["id"] not in ids, f"duplicate id {r['id']}"
        q = " ".join(r["question"].lower().split())
        assert q not in questions, f"duplicate question {r['id']}"

    # and the holdout itself must not repeat internally
    own_ids = [r["id"] for r in holdout]
    assert len(own_ids) == len(set(own_ids))
    own_q = [" ".join(r["question"].lower().split()) for r in holdout]
    assert len(own_q) == len(set(own_q))

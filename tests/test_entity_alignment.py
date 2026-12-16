"""Answer-level entity alignment — regression tests.

Guards the reproduced failure: "What documents are required for opening a
savings bank account for an individual?" used to be displayed as
``status=answered`` with verbatim, correctly-cited quotations about an *SHG*
CDD exemption and an *FPI* documentation exemption.  The check can only
refuse, never answer, and was validated read-only against all three question
sets before adoption (0 conflicts among the 8 dev / 32 gold / 15 holdout
answered questions).
"""

from __future__ import annotations

import pytest

from src import config
from src.generation.answerability import entities_in, entity_conflict
from src.generation.refusal_handler import INSUFFICIENT_EVIDENCE, build_refusal

# ---------------------------------------------------------------- unit


def test_conflict_detected_for_reproduced_failure() -> None:
    question = (
        "What documents are required for opening a savings bank account "
        "for an individual?"
    )
    answer = (
        "51 * Not required while opening the bank account. (1) The bank "
        "shall not require CDD of all the members of an SHG while opening "
        "the savings bank account of the SHG."
    )
    conflict = entity_conflict(question, answer)
    assert conflict is not None
    assert conflict["question_entities"] == ["individual"]
    assert set(conflict["answer_entities"]) == {"shg"}


def test_aligned_answer_is_not_refused() -> None:
    question = "For opening an account of a partnership firm, which deed must the bank obtain?"
    answer = "The bank shall obtain certified copies of the partnership deed."
    assert entity_conflict(question, answer) is None


def test_answer_without_listed_entities_is_neutral() -> None:
    # Pronouns / generic wording must never trigger a refusal.
    question = "What documents are required for an individual?"
    answer = "The applicant must submit proof of identity and address."
    assert entity_conflict(question, answer) is None


def test_comparison_answer_mentioning_the_asked_entity_passes() -> None:
    question = "How does CDD differ for an individual and an SHG?"
    answer = "For an individual the bank obtains OVDs; for an SHG only office bearers."
    assert entity_conflict(question, answer) is None


def test_question_without_entity_is_never_refused() -> None:
    assert entity_conflict("What is KYC?", "KYC means know your customer.") is None


def test_insufficient_evidence_uses_the_spec_message() -> None:
    payload = build_refusal("entity_mismatch")
    assert payload["answer"] == INSUFFICIENT_EVIDENCE
    assert payload["answer"].startswith(
        "Insufficient evidence: The uploaded regulatory documents do not "
        "contain enough information"
    )
    assert payload["reason"] == "entity_mismatch"
    # the specific explanation survives as the uncertainty note
    assert "different type of customer" in payload["uncertainty_note"]


def test_entity_vocabulary_is_conservative() -> None:
    # Generic words must not be entity types (they would fire constantly).
    assert entities_in("What must a person or customer do?") == set()


# ------------------------------------------------- integration (corpus)

pytestmark = pytest.mark.skipif(
    not (config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()),
    reason="corpus / index not built",
)

REPORTED_QUESTION = (
    "What documents are required for opening a savings bank account "
    "for an individual?"
)


def test_reported_bug_question_is_never_mislabeled() -> None:
    """The reproduced failure must not come back as a confident 'answered'."""
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    res = pipe.answer(REPORTED_QUESTION, "rbi_kyc", force_extractive=True)
    if res.status == "answered":
        # If the corpus ever surfaces a genuine answer, it must be about
        # individuals — never SHG/FPI content displayed as an answer.
        answer_text = " ".join(
            [str(res.payload.get("answer", ""))]
            + [str(c) for c in res.payload.get("important_conditions") or []]
        )
        assert entity_conflict(REPORTED_QUESTION, answer_text) is None
        assert res.citations
    else:
        assert res.status == "not_found"
        assert res.payload.get("reason") == "entity_mismatch"
        assert res.payload["answer"] == INSUFFICIENT_EVIDENCE
        assert res.citations == []


def test_aligned_question_still_answers_after_the_check() -> None:
    """The check must not blanket-refuse: a real individual question works."""
    from src.pipeline import get_pipeline

    pipe = get_pipeline("hybrid")
    if not pipe.ready:
        pytest.skip(pipe.error)
    res = pipe.answer(
        "What is a Small Account and what limits does it carry?",
        "rbi_kyc",
        force_extractive=True,
    )
    assert res.status == "answered", res.payload

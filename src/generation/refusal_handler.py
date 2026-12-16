"""Refusal payloads.

A refusal is a first-class, structured result - never a silent failure.  The
reason is recorded so the evaluation can distinguish "question genuinely not in
this document" from "retrieval missed it".
"""

from __future__ import annotations

from typing import Dict, Optional

from src.generation.prompts import NOT_FOUND_PAYLOAD

# The fixed insufficient-evidence message required by the product spec: every
# "the documents do not contain enough information" refusal says exactly this,
# whatever the underlying gate check was.
INSUFFICIENT_EVIDENCE = (
    "Insufficient evidence: The uploaded regulatory documents do not "
    "contain enough information to answer this question reliably."
)

# Reasons that are, by definition, "the corpus cannot answer this": their
# user-facing answer is the fixed message above; the specific gate check that
# fired is kept as the uncertainty note (and in payload["reason"] / diagnostics
# for the UI and the evaluation).
EVIDENCE_REASONS = {
    "no_candidates",
    "low_lexical_coverage",
    "no_relevant_match",
    "weak_fused_ranking",
    "insufficient_evidence",
    "term_outside_corpus",
    "entity_mismatch",
}

REASON_TEXT = {
    "no_candidates": (
        "No relevant passage was found in the selected document."
    ),
    "low_lexical_coverage": (
        "The retrieved passages do not cover enough of the question, so the "
        "document does not appear to contain the requested information."
    ),
    "no_relevant_match": (
        "Neither keyword nor semantic search found a passage matching this "
        "question in the selected document."
    ),
    "weak_fused_ranking": (
        "The combined keyword and semantic ranking is too weak to support a "
        "reliable answer from this document."
    ),
    "insufficient_evidence": (
        "The retrieved evidence is insufficient to answer this question "
        "reliably."
    ),
    "entity_mismatch": (
        "The passages that matched this question are about a different type "
        "of customer than the one asked about, so they do not answer it."
    ),
    "prompt_injection": (
        "This input attempts to override the assistant's instructions rather "
        "than ask about the document, so it was not processed. Ask a question "
        "about the selected document instead."
    ),
    "no_verifiable_citation": (
        "The generated answer could not be traced back to a verifiable "
        "passage in the document, so it was not shown."
    ),
    "provider_error": (
        "Automatic answer synthesis is unavailable right now. The retrieved "
        "source passages and citations are shown below instead."
    ),
}


def build_refusal(
    reason: str,
    diagnostics: Optional[Dict] = None,
    note: Optional[str] = None,
) -> Dict:
    specific = REASON_TEXT.get(reason, REASON_TEXT["insufficient_evidence"])
    payload = dict(NOT_FOUND_PAYLOAD)
    if reason in EVIDENCE_REASONS:
        payload["answer"] = INSUFFICIENT_EVIDENCE
        payload["uncertainty_note"] = note or specific
    else:
        payload["answer"] = specific
        payload["uncertainty_note"] = note or specific
    payload["reason"] = reason
    payload["diagnostics"] = diagnostics or {}
    return payload

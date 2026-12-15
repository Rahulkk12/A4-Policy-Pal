"""Refusal payloads.

A refusal is a first-class, structured result - never a silent failure.  The
reason is recorded so the evaluation can distinguish "question genuinely not in
this document" from "retrieval missed it".
"""

from __future__ import annotations

from typing import Dict, Optional

from src.generation.prompts import NOT_FOUND_PAYLOAD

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
    text = REASON_TEXT.get(reason, REASON_TEXT["insufficient_evidence"])
    payload = dict(NOT_FOUND_PAYLOAD)
    payload["answer"] = text
    payload["uncertainty_note"] = note or text
    payload["reason"] = reason
    payload["diagnostics"] = diagnostics or {}
    return payload

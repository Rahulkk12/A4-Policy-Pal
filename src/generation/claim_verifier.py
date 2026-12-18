"""Conservative checks that generated claims are supported by cited text.

This is a lexical check, not a proof of legal entailment. Uncertain claims
trigger the extractive fallback so the reader can inspect the source wording.
"""

from __future__ import annotations

import re
from typing import Dict, Sequence

from src import config
from src.generation.citation_validator import normalize_for_match
from src.retrieval.tokenizer import tokenize

_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "for",
         "on", "by", "as", "at", "it", "this", "that", "with", "from", "be"}
_MODALS = {"shall": "must", "must": "must", "may": "may", "can": "may"}
_NEGATIVE = {"not", "no", "never", "without", "unless"}


def _parts(text: str) -> list[str]:
    text = re.sub(r"\[S\d{1,3}\]", "", text or "")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])|\n+", text)
    return [re.sub(r"^\s*(?:[-*#]+\s*|\d+[.)]\s+)", "", p).strip()
            for p in parts if p.strip()]


def _terms(text: str) -> set[str]:
    return {_MODALS.get(t, t) for t in tokenize(text, drop_stopwords=False)
            if t not in _STOP}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?%?", text)}


def verify_claims(answer: str, conditions: Sequence[str], citations: Sequence) -> Dict:
    """Check each sentence against at least one already verified citation."""
    claims = [p for text in [answer, *conditions] for p in _parts(text)
              if _terms(p) and p.strip(" *:#.").lower() not in
              {"answer", "important conditions", "sources", "citations"}]
    excerpts = [p for citation in citations for p in _parts(citation.quote)]
    unsupported = []
    for claim in claims:
        terms = _terms(claim)
        if len(terms) < 3:
            unsupported.append(claim)
            continue
        numbers = _numbers(claim)
        normalized = normalize_for_match(claim).strip(" .")
        supported = False
        for excerpt in excerpts:
            source = _terms(excerpt)
            if normalized and normalized in normalize_for_match(excerpt):
                supported = True
                break
            if not numbers.issubset(_numbers(excerpt)):
                continue
            if bool(terms & _NEGATIVE) != bool(source & _NEGATIVE):
                continue
            if "must" in terms and "must" not in source:
                continue
            if "may" in terms and "may" not in source:
                continue
            if len(terms & source) / len(terms) >= config.CLAIM_MIN_COVERAGE:
                supported = True
                break
        if not supported:
            unsupported.append(claim)
    return {"passed": bool(claims and excerpts) and not unsupported,
            "claims_checked": len(claims), "unsupported_count": len(unsupported)}

"""Extractive answer selection: pick the sentences that answer the question.

Strategy (chosen on the dev set, never on gold):

1. Tokenise the question into *content* terms (stopwords and wh-words dropped).
2. Score every candidate sentence by IDF-weighted overlap with those terms -
   rare, distinctive words like ``benami`` or ``withdrawals`` count far more
   than ``account`` or ``bank``, which appear on hundreds of pages.
3. Normalise by ``sqrt(sentence content length)`` so a 60-word section intro
   cannot outrank the short sentence that actually contains the answer.
4. Greedily take sentences in that order, keeping only ones that cover at
   least one *still-uncovered* question term, stopping as soon as nothing new
   is covered (or after ``MAX_SENTENCES``).

The result is a short, verbatim, citation-backed answer - never a paraphrase.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.retrieval.hybrid_retriever import CONTENT_STOP, Evidence

MAX_SENTENCES = 3
MIN_SENTENCE_LEN = 25

_WORD = re.compile(r"[a-z0-9%₹][a-z0-9₹%.,'-]*")


def word_tokens(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


def question_terms(question: str) -> List[str]:
    """Content terms of the question; falls back to plain words if needed."""
    terms = [t for t in word_tokens(question) if len(t) > 2 and t not in CONTENT_STOP]
    if not terms:
        terms = [t for t in word_tokens(question) if len(t) > 2]
    return terms


def split_candidates(text: str) -> List[str]:
    """Join PDF line-wraps, then split into candidate sentences.

    Splitting on raw newlines would shatter a sentence like "The bank shall
    also display its\\n\\napproved policy in public domain..." into fragments
    that no longer contain the answer.  Joining first also keeps every row of
    a table in one candidate.
    """
    flat = re.sub(r"\s*\n\s*", " ", text or "")
    parts = re.split(r"(?<=[.;:])\s+", flat)
    return [" ".join(p.split()) for p in parts if p.strip()]


def build_idf(question_terms_: Iterable[str], bm25, document_id: str) -> Dict[str, float]:
    """IDF weight per question term, measured inside the selected document."""
    terms = set(question_terms_)
    if bm25 is None or not document_id:
        return {t: 1.0 for t in terms}
    return {t: bm25.idf(t, document_id) for t in terms}


def select_sentences(
    question: str,
    evidence: Sequence[Evidence],
    idf_of: Optional[Dict[str, float]] = None,
    top_n: int = MAX_SENTENCES,
) -> List[Tuple[str, Evidence]]:
    """Return ``[(sentence, evidence), ...]`` answering ``question``."""
    terms = question_terms(question)
    if not terms:
        return []
    q_set = set(terms)
    idf_of = idf_of or {}

    def idf(token: str) -> float:
        return float(idf_of.get(token, 1.0))

    ranked: List[Tuple[float, int, str, Evidence, set]] = []
    for ev in evidence:
        for sent in split_candidates(ev.chunk.get("text", "")):
            if len(sent) < MIN_SENTENCE_LEN:
                continue
            sent_terms = set(word_tokens(sent))
            overlap = q_set & sent_terms
            if not overlap:
                continue
            weighted = sum(idf(t) for t in overlap)
            n_sent = len({t for t in sent_terms if len(t) > 2 and t not in CONTENT_STOP})
            score = weighted / math.sqrt(max(n_sent, 1))
            ranked.append((score, -n_sent, sent, ev, overlap))

    # Densest-first; break ties towards the shorter, more self-contained
    # sentence.  A section intro ending in ":" is naturally penalised by the
    # length normalisation rather than hard-dropped - it can be a real lead-in.
    ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))

    picked: List[Tuple[str, Evidence]] = []
    seen: set = set()
    remaining = set(q_set)
    for _, _, sent, ev, overlap in ranked:
        if sent in seen or not (remaining & overlap):
            continue
        seen.add(sent)
        picked.append((sent, ev))
        remaining -= overlap
        if len(picked) >= top_n or not remaining:
            break
    return picked

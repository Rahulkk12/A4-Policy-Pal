"""Answer-level subject validation: does the answer address the entity the
question actually asked about?

Why this exists (diagnosed on the development set and a reproduced failure,
never fitted to test answers): lexical coverage - even measured per passage -
cannot separate "documents required for an *individual*" from a passage about
*SHG* or *FPI* account opening, because the generic words (documents, opening,
bank, account) occur in both.  The distinguishing signal is the entity type.

Rule (deliberately conservative - it can only refuse, never answer):

* extract the entity types the QUESTION names (e.g. individual, partnership
  firm, SHG, FPI) from a fixed, auditable pattern table;
* extract the entity types the ANSWER text mentions;
* refuse only when the question names at least one entity, the answer names at
  at least one entity, and the two sets are **disjoint** - i.e. the answer is
  about a different kind of customer than the one asked about.

An answer that mentions no listed entity (pronouns, "the customer", "the
applicant") is never refused by this check; neither is a comparison answer
that mentions the asked entity alongside others.

Measured before adoption (read-only probe over all three question sets,
hybrid + forced extractive): 0 conflicts among the 8 dev / 32 gold / 15
holdout answered questions, and the reproduced failure
("...savings bank account for an individual?" -> SHG + FPI sentences) is
caught as a conflict.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

# Conservative, auditable entity vocabulary.  Only unambiguous regulatory
# customer types are listed; generic words ("person", "customer", "entity")
# are deliberately excluded so the check can never fire on them.
ENTITY_PATTERNS = {
    "individual": re.compile(r"\bindividuals?\b|\bnatural persons?\b", re.I),
    "partnership": re.compile(r"\bpartnership\b", re.I),
    "company": re.compile(r"\bcompan(?:y|ies)\b", re.I),
    "trust": re.compile(r"\btrust\b", re.I),
    "society": re.compile(r"\bsociet(?:y|ies)\b", re.I),
    "shg": re.compile(r"\bshgs?\b|\bself[- ]help groups?\b", re.I),
    "fpi": re.compile(r"\bfpis?\b|\bforeign portfolio investors?\b", re.I),
    "minor": re.compile(r"\bminors?\b", re.I),
    "student": re.compile(r"\bstudents?\b", re.I),
    "senior_citizen": re.compile(r"\bsenior citizens?\b", re.I),
    "juridical_person": re.compile(r"\bjuridical\b", re.I),
    "nri": re.compile(r"\bnris?\b|\bnon-resident indians?\b", re.I),
}


def entities_in(text: str) -> set:
    """Entity types mentioned in ``text``."""
    return {k for k, p in ENTITY_PATTERNS.items() if p.search(text or "")}


def entity_conflict(question: str, answer_text: str) -> Optional[Dict]:
    """Return a conflict descriptor when the answer is about the wrong
    entity type, else ``None``."""
    qe = entities_in(question)
    ae = entities_in(answer_text)
    if qe and ae and not (qe & ae):
        return {
            "question_entities": sorted(qe),
            "answer_entities": sorted(ae),
            "check": "entity_alignment",
        }
    return None

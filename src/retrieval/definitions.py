"""Definitional-query helpers shared by retrieval re-ranking and selection.

Regulatory documents define their own terms with patterns like::

    'Periodic Updation' means ...
    "Debit Hold" is defined as ...
    Upgradation of Credit Card means enhancement ...

A question that asks *how a document defines X* is therefore best answered by
the chunk that contains the definition sentence, even when BM25/dense rank it
outside the top candidates (long definitional chunks are penalised by length
and by boilerplate surrounding them).  Both the hybrid re-ranker and the
extractive selector use the same two helpers so the boost is consistent.
"""

from __future__ import annotations

import re
from typing import Optional

# "How does the KYC Directions define Periodic Updation?"
# "What does the LODR Regulations mean by 'material event'?"
# "How is 'net worth' defined in the Cards Directions?"
_DEFINE_VERBS = r"(?:define|defines|defined|mean|means|denote|denotes)"
_SUBJECT_RE = re.compile(
    rf"""
    (?:
        how\s+(?:does|do|is|are)\s+\S+(?:\s+\S+){{0,6}}?\s+{_DEFINE_VERBS}\s+
        | what\s+(?:does|do)\s+\S+(?:\s+\S+){{0,6}}?\s+mean\s+by\s+
        | how\s+is\s+
    )
    ['"]?([a-z][a-z0-9\s'&/-]{{2,60}}?)['"]?\s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

# The definition side: "'Periodic Updation' means ...", "X is defined as ...".
_DEFINES_RE = re.compile(
    r"""
    (?:^|[\s(\[]['"]?)                       # start / opening quote
    (?P<term>[A-Za-z][A-Za-z0-9&/' -]{2,60}?)
    ['"]?\s*
    (?:\(|:|,|\s)?\s*
    (?:is\s+)?(?:defined\s+as|means?|denotes?|shall\s+mean)\s+
    """,
    re.VERBOSE | re.IGNORECASE,
)


def definitional_subject(query: str) -> Optional[str]:
    """Return the term a definitional question asks about, else ``None``.

    Only fires on explicit "define/mean/denote" phrasing, so ordinary
    questions never trigger the re-ranking path.
    """
    q = " ".join((query or "").split()).rstrip("?.!,;:")
    m = _SUBJECT_RE.search(q)
    if not m:
        return None
    subject = m.group(1).strip(" .?!,;:'\"")
    # Drop leading document-name glue: "the KYC Directions define X" is
    # handled by the verb pattern; leftovers like "the" are trimmed here.
    words = subject.split()
    while words and words[0] in {"the", "a", "an", "of", "in", "under"}:
        words.pop(0)
    # Re-strip after glue removal: "define a 'Debit Hold'" leaves the
    # quote attached to the first remaining word.
    subject = " ".join(words).strip(" .?!,;:'\"")
    if len(subject) < 3:
        return None
    return subject.lower()


def defines_term(text: str, subject: Optional[str]) -> bool:
    """True when ``text`` contains a definition sentence for ``subject``.

    Matches ``'<subject>' means ...`` and ``<subject> is defined as ...``
    with flexible whitespace/quotes, case-insensitively.  The subject is
    matched loosely (any run of non-space characters between its words) so
    hyphen/quote differences in the PDF do not defeat it.
    """
    if not subject or not text:
        return False
    for src, dst in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(src, dst)  # PDFs use typographic quotes
    words = [w for w in re.split(r"[\s/]+", subject) if w]
    if not words:
        return False
    flexible = r"[\s'\"’‘\-–—]*".join(re.escape(w) for w in words)
    # The definition is often preceded by a footnote/serial marker
    # ("2‘Debit Hold’ means ...", "(xiii) ‘Periodic Updation’ means").
    pattern = (
        rf"(?:^|[\s(\[\d,;])\s*['\"]?{flexible}['\"]?\s*"
        rf"(?:\([^)]*\)\s*)?(?:is\s+)?(?:defined\s+as|means?|denotes?|shall\s+mean)\s+"
    )
    return re.search(pattern, text, re.IGNORECASE) is not None

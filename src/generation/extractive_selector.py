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

Candidate construction is also mechanism-driven (diagnosed on dev/gold, never
fitted to test answers):

* **table rows** - a table chunk becomes header-prefixed row candidates
  (``Sr. No. | Type of Service | 6 | Stop payment``) so one row can win on
  its own instead of the whole table losing under the length normalisation;
* **colon lead-ins** - a candidate ending in ``:`` is never self-contained,
  so it is merged with its continuation (``... exchange: INR 200 crores``)
  instead of being selected alone;
* **abbreviation splits** - re-joins splits after ``viz.``, ``Sl No.`` etc.
  that shatter a sentence mid-thought;
* **page-break fragments** - an incomplete candidate whose tail already
  appears verbatim inside a complete sentence is dropped (the complete
  sentence carries the same content and the terminal punctuation);
* **definitional questions** - when the question asks how the document
  *defines* a term, the definition sentence gets a score bonus.

The result is a short, verbatim, citation-backed answer - never a paraphrase.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.retrieval.definitions import definitional_subject, defines_term
from src.retrieval.hybrid_retriever import CONTENT_STOP, Evidence
from src.retrieval.tokenizer import light_stem, normalize_text

MAX_SENTENCES = 3
MIN_SENTENCE_LEN = 25
FRAGMENT_TAIL_WORDS = 5  # tail words that must appear in a complete sentence
DEFINITIONAL_BONUS = 3.0
# Table rows are the atomic answer units of a table, but a row whose cell
# contains a paragraph is heavily penalised by the sqrt-length normalisation
# against a short prose sentence that merely repeats the question.  The bonus
# restores parity so the row (which carries the actual value) can win.
TABLE_ROW_BONUS = 2.0

_WORD = re.compile(r"[a-z0-9%₹][a-z0-9₹%.,'-]*")

# Tokens after which a "." does not end a sentence; splitting there used to
# turn "... for more than three viz. days." into a puncture fragment.
_ABBREVIATIONS = {
    "viz", "e.g", "i.e", "w.r.t", "vs", "approx", "al", "ibid", "cf",
    "no", "sr", "shri", "smt", "dr", "mr", "mrs", "rs", "sec", "reg",
    "para", "cl", "govt", "dept", "kg", "km", "mm", "ed", "vol", "ref",
    "fig", "min", "max", "q.v", "op.cit", "u.s", "u.k", "u.n", "inc",
    "ltd", "co", "corp", "dept", "st", "ave",
}

_CURLY = (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'))


def _norm_ws(s: str) -> str:
    """Whitespace-collapsed, quote-folded, lower-cased form for comparisons."""
    out = s or ""
    for src, dst in _CURLY:
        out = out.replace(src, dst)
    return re.sub(r"\s+", " ", out).strip().lower()


def word_tokens(text: str) -> List[str]:
    """Content words of ``text``, normalised like the BM25 index.

    Runs the shared :func:`normalize_text` first so selector tokens match
    index tokens exactly: curly apostrophes folded (``month's`` ==
    ``month’s``), ``₹``/``$`` expanded (``₹100`` == ``INR 100``), and
    ``2025 – 26`` folded to ``2025-26``; then edge punctuation stripped and
    regular plurals folded via the shared ``light_stem``.
    """
    out: List[str] = []
    for tok in _WORD.findall(normalize_text(text or "")):
        tok = tok.strip(".,;:!?\"'")
        if not tok:
            continue
        if tok.isalpha() and len(tok) > 3:
            tok = light_stem(tok)
        out.append(tok)
    return out


def question_terms(question: str) -> List[str]:
    """Content terms of the question; falls back to plain words if needed."""
    terms = [t for t in word_tokens(question) if len(t) > 2 and t not in CONTENT_STOP]
    if not terms:
        terms = [t for t in word_tokens(question) if len(t) > 2]
    return terms


def _ends_with_abbreviation(part: str) -> bool:
    p = part.rstrip()
    if not p.endswith("."):
        return False
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", p)
    if not m:
        return False
    return m.group(1).rstrip(".").lower() in _ABBREVIATIONS


def _sentence_parts(text: str) -> List[str]:
    """Join PDF line-wraps, split into sentences, repair known shatters."""
    flat = re.sub(r"\s*\n\s*", " ", text or "")
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.;:])\s+", flat) if p.strip()]

    # Re-join splits that landed right after an abbreviation.
    joined: List[str] = []
    for p in parts:
        if joined and _ends_with_abbreviation(joined[-1]):
            joined[-1] = joined[-1] + " " + p
        else:
            joined.append(p)

    # A lead-in ending in ":" never answers by itself: merge it with its
    # continuation (repeatedly, for nested "the following: (1) ... is:" lists).
    # A lead-in whose chain never reaches real content is dropped - it is
    # incomplete by construction.
    out: List[str] = []
    i = 0
    while i < len(joined):
        p = joined[i]
        if not p.endswith(":"):
            out.append(p)
            i += 1
            continue
        merged = p
        consumed: List[str] = []
        j = i + 1
        while j < len(joined) and merged.endswith(":"):
            consumed.append(joined[j])
            merged = merged + " " + joined[j]
            j += 1
        if not merged.endswith(":"):
            out.append(merged)
        # The continuation parts remain selectable on their own too (unless
        # they are themselves bare lead-ins).
        out.extend(c for c in consumed if not c.endswith(":"))
        i = j
    return out


_COLUMN_PLACEHOLDER = re.compile(r"^column\s*\d+$", re.IGNORECASE)
# Ingestion metadata printed above a table, never an answer candidate.
_META_PREFIXES = ("table title:", "table headers:", "footnote:", "note:")


def _table_rows(text: str) -> Optional[List[str]]:
    """Row candidates for a markdown-style table chunk.

    Three kinds of rows are handled the way a reader would handle them:

    * **banner rows** - a row whose first cell is empty labels the rows that
      follow it (``Scenario 1 - Credit of refund ...``).  The banner text is
      carried onto those rows so a data row that never repeats the label
      still matches a question that names it (``In Scenario 1 ...``);
      a lowercase banner line is a wrapped continuation of the previous one,
      an uppercase one starts a new label.
    * **junk headers** - ``Column 1 | Column 2 | Column 3`` carries no
      semantics, so rows are not prefixed with it;
    * **real headers** - kept as a prefix so a row like
      ``Within three working days | Zero liability`` is self-contained.
    """
    lines = [l.strip() for l in (text or "").splitlines()]
    row_lines = [l for l in lines if l.startswith("|")]
    if len(row_lines) < 2:
        return None
    header: Optional[List[str]] = None
    rows: List[List[str]] = []
    for line in row_lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and all(c and set(c) <= set("-: ") for c in cells):
            continue  # |---|---| separator row
        if header is None:
            header = cells
            continue
        rows.append(cells)
    if header is None or not rows:
        return None
    junk_header = all(_COLUMN_PLACEHOLDER.match(c or "") for c in header) or not any(
        header
    )
    banner = ""
    out: List[str] = []
    for cells in rows:
        non_empty = [c for c in cells if c]
        first = cells[0]
        # A spanning label: exactly one filled cell, not in column 1
        # (``|  | Scenario 1 - Credit of refund ... |  |``).  A data row with
        # an empty first cell (merged layout) has several filled cells and
        # must stay selectable.
        if len(non_empty) == 1 and not first:
            label = non_empty[0]
            # A lowercase line is the wrapped tail of the previous banner.
            if banner and label[:1].islower():
                banner = f"{banner} {label}"
            else:
                banner = label
            continue
        parts: List[str] = []
        if banner:
            parts.append(banner)
        if not junk_header:
            parts.extend(c for c in header if c)
        parts.extend(non_empty)
        cand = " | ".join(parts)
        out.append(" ".join(cand.split()))
    return out or None


def _dedup(cands: Sequence[str]) -> List[str]:
    """Exact dedup within one chunk (overlapping sections repeat text)."""
    seen: set = set()
    out: List[str] = []
    for c in cands:
        key = _norm_ws(c)
        if key and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _drop_fragments(sents: Sequence[str]) -> List[str]:
    """Drop incomplete page-break shards whose tail appears verbatim inside
    one of the *complete* sentences available for selection.

    Runs across all evidence chunks in :func:`select_sentences`, because the
    shard and its complete twin usually live in different (overlapping)
    chunks.  The complete sentence keeps the same content plus the terminal
    punctuation, so nothing answer-bearing is lost.
    """
    complete = [_norm_ws(s) for s in sents if s.rstrip()[-1:] in ".?!"]
    out: List[str] = []
    for s in sents:
        if s.rstrip()[-1:] in ".?!":
            out.append(s)
            continue
        words = _norm_ws(s).split()
        if len(words) >= FRAGMENT_TAIL_WORDS and complete:
            tail = " ".join(words[-FRAGMENT_TAIL_WORDS:])
            if any(tail in c for c in complete):
                continue  # the complete sentence already carries this content
        out.append(s)
    return out


def split_candidates(text: str) -> List[str]:
    """Turn a chunk's text into selectable answer candidates.

    Table chunks (markdown ``| ... |`` rows) yield one candidate per row,
    each prefixed with the table header so it is self-contained; the
    non-row lines (title / headers / surrounding prose) are sentence-split
    as usual.  Text chunks are sentence-split with abbreviation repair and
    colon-lead-in merging.
    """
    text = text or ""
    rows = _table_rows(text)
    if rows is None:
        return _dedup(_sentence_parts(text))
    out: List[str] = list(rows)
    prose = " ".join(
        l
        for l in text.splitlines()
        if not l.strip().startswith("|")
        and not l.strip().lower().startswith(_META_PREFIXES)
    )
    if prose.strip():
        out.extend(_sentence_parts(prose))
    return _dedup(out)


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
    subject = definitional_subject(question)

    def idf(token: str) -> float:
        return float(idf_of.get(token, 1.0))

    ranked: List[Tuple[float, int, str, Evidence, set]] = []
    raw: List[Tuple[str, Evidence, set, bool]] = []
    for ev in evidence:
        text = ev.chunk.get("text", "")
        row_set = set(_table_rows(text) or ())
        for sent in split_candidates(text):
            if len(sent) < MIN_SENTENCE_LEN:
                continue
            sent_terms = set(word_tokens(sent))
            overlap = q_set & sent_terms
            if not overlap:
                continue
            raw.append((sent, ev, overlap, sent in row_set))

    # Cross-chunk: a page-break shard loses to the complete sentence that
    # already contains its tail (the complete one can be cited properly).
    keep = set(_drop_fragments([s for s, _, _, _ in raw]))
    raw = [(s, ev, ov, is_row) for s, ev, ov, is_row in raw if s in keep]

    for sent, ev, overlap, is_row in raw:
        sent_terms = set(word_tokens(sent))
        weighted = sum(idf(t) for t in overlap)
        n_sent = len({t for t in sent_terms if len(t) > 2 and t not in CONTENT_STOP})
        score = weighted / math.sqrt(max(n_sent, 1))
        if is_row:
            score *= TABLE_ROW_BONUS
        if subject and defines_term(sent, subject):
            score *= DEFINITIONAL_BONUS
        ranked.append((score, -n_sent, sent, ev, overlap))

    # Densest-first; break ties towards the shorter, more self-contained
    # sentence.  A section intro ending in ":" is never a candidate (it was
    # merged with its continuation during splitting).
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

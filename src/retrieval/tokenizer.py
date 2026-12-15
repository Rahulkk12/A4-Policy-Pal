"""Shared text normalisation and tokenisation for lexical retrieval.

BM25 does **not** stem or drop stop-words by itself, so tokenisation is done
explicitly and identically at index time and query time.  The tokeniser keeps

* clause / section numbers (``38.``, ``(a)``),
* dates and amounts (``5,000``, ``₹10,000``, ``24x7``),
* percentages (``2%``, ``0.5 per cent``),
* legal terms (``Know Your Customer``, ``beneficial ownership``).
"""

from __future__ import annotations

import re
from typing import List

# Typographic variants that PDFs produce and users never intend to differ.
_QUOTES = {
    "\u2018": "'",  # ‘
    "\u2019": "'",  # ’
    "\u201c": '"',  # “
    "\u201d": '"',  # ”
    "\u2032": "'",  # ′
    "\u2033": '"',  # ″
}

_TOKEN_RE = re.compile(
    r"""
    \d{1,3}(?:,\d{2,3})+(?:\.\d+)?   # comma-grouped amounts: 5,000 / 1,00,000
    | ₹\s?\d[\d,]*(?:\.\d+)?          # rupee amounts
    | \d[\d,]*(?:\.\d+)?\s?%          # percentages
    | [a-z0-9]+(?:[.\-'][a-z0-9]+)*   # words with internal punctuation
    | \d+(?:\.\d+)?                   # plain numbers
    """,
    re.VERBOSE,
)

_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "for", "on",
    "by", "be", "as", "at", "it", "this", "that", "with", "shall", "may",
    "not", "any", "from", "under", "which", "been", "was", "were", "his",
    "her", "they", "their", "its", "if", "but", "or", "per", "into", "than",
    "then", "such", "also", "have", "has", "had", "must", "should", "would",
    "can", "will", "all", "each", "every", "no", "none", "when", "where",
    "who", "what", "how", "why", "whoever", "anyone", "anything",
}

# Keep regulatory glue words: they carry meaning in legal text.
_KEEP = {"no", "not", "any", "all", "per", "under", "within", "unless"}


def normalize_text(text: str) -> str:
    """Lower-case and normalise whitespace/unicode for indexing."""
    text = text.replace("\u20b9", "INR ").replace("$", "USD ")
    for src, dst in _QUOTES.items():
        text = text.replace(src, dst)
    # "2025 – 26" / "2025 — 26" (en/em dash) -> "2025-26" so fiscal-year
    # tokens match the query form "2025-26".
    text = re.sub(r"(?<=\d)\s*[\u2013\u2014\u2212]\s*(?=\d)", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def light_stem(token: str) -> str:
    """Conservative plural/suffix normalisation shared by index and query.

    Deliberately timid: only regular English plurals (``societies`` ->
    ``society``, ``cheques`` -> ``cheque``) and never touches tokens that
    look like amounts, percentages or regulatory identifiers.  Applied
    identically at index time and query time so the BM25 index stays
    consistent.
    """
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"          # societies -> society
    if token.endswith(("ches", "shes", "xes", "zes", "sses")):
        return token[:-2]                # branches -> branch, boxes -> box
    if token.endswith("ss") or token.endswith("us") or token.endswith("is"):
        return token                     # address / status / basis: keep
    if token.endswith("s") and not token.endswith("is"):
        return token[:-1]                # withdrawals -> withdrawal
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """Deterministic token stream shared by index and query."""
    text = normalize_text(text)
    tokens: List[str] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0).strip(".,;:'\"")
        if not tok:
            continue
        if drop_stopwords and tok in _STOPWORDS and tok not in _KEEP:
            continue
        # Stem only plain words; amounts/dates/identifiers pass through.
        if tok.isalpha() and len(tok) > 3:
            tok = light_stem(tok)
        tokens.append(tok)
        # Also emit number units split from words: "2%" -> "2", "percent"
        if tok.endswith("%"):
            tokens.append(tok[:-1])
        # Comma-grouped amounts are also indexed without separators so that
        # "5,000", "5000" and "Rs 5000" all match each other.
        if "," in tok and tok.replace(",", "").isdigit():
            tokens.append(tok.replace(",", ""))
    return tokens


def tokenize_query(text: str) -> List[str]:
    """Query tokenisation: same stream plus a couple of safety extras."""
    toks = tokenize(text)
    # Keep unigrams that a user typed verbatim (exact regulatory phrases).
    for m in re.finditer(r"\b\d{1,4}[a-z]?\b", normalize_text(text)):
        if m.group(0) not in toks:
            toks.append(m.group(0))
    return toks

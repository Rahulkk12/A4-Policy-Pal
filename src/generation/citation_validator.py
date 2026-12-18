"""Citation verification.

The model only ever sees ``source_id`` labels; page numbers, document titles
and versions are attached by this module from the stored metadata.  A quote is
accepted only when it occurs verbatim (modulo whitespace) inside the chunk that
the source id points at, and that chunk must belong to the document the user
selected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src.generation.output_parser import AnswerPayload
from src.utils.page_map import resolve_quote_page


def normalize_for_match(text: str) -> str:
    """Whitespace-insensitive, case-insensitive form used for quote matching."""
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class VerifiedCitation:
    source_id: str
    quote: str
    page_number: int
    document_id: str
    chunk_id: str
    content_type: str
    section: Optional[str] = None
    clause: Optional[str] = None
    table_id: Optional[str] = None
    printed_page_label: Optional[str] = None
    document_title: str = ""
    document_version: str = ""
    support_score: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "source_id": self.source_id,
            "quote": self.quote,
            "page_number": self.page_number,
            "printed_page_label": self.printed_page_label,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "document_version": self.document_version,
            "chunk_id": self.chunk_id,
            "content_type": self.content_type,
            "section": self.section,
            "clause": self.clause,
            "table_id": self.table_id,
            "support_score": round(self.support_score, 3),
            "verification": "verified",
        }


@dataclass
class RejectedCitation:
    source_id: str
    quote: str
    reason: str

    def to_dict(self) -> Dict:
        return {
            "source_id": self.source_id,
            "quote": self.quote,
            "reason": self.reason,
            "verification": "rejected",
        }


@dataclass
class CitationReport:
    verified: List[VerifiedCitation] = field(default_factory=list)
    rejected: List[RejectedCitation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.verified)

    @property
    def fabricated(self) -> bool:
        """True when the model cited something that does not exist."""
        return any(r.reason == "unknown_source_id" for r in self.rejected)


def _answer_tokens(answer: str) -> set:
    return {
        t
        for t in re.findall(r"[a-z0-9₹%][a-z0-9₹%.,'-]*", answer.lower())
        if len(t) > 2
    }


def support_score(quote: str, answer: str) -> float:
    """Token overlap between the quote and the generated answer (0..1)."""
    a = _answer_tokens(answer)
    q = _answer_tokens(quote)
    if not a or not q:
        return 0.0
    return len(a & q) / len(a)


def _cells_present(needle: str, haystack: str) -> bool:
    """Table-row fallback: every substantial cell of the quote occurs verbatim.

    The selector rebuilds a row as ``header | cell | cell`` for scoring, but
    the chunk stores it as markdown lines (``| header |`` / ``|---|`` /
    ``| cell |``), so the joined form is not a contiguous substring.  The
    citation is accepted only when *all* substantial cells appear in the
    source chunk - a fabricated cell fails immediately.
    """
    checked = 0
    for cell in needle.split("|"):
        cell = normalize_for_match(cell.strip())
        if len(cell) < 3 or set(cell) <= set("-: "):
            continue  # separators and trivial fragments
        if cell not in haystack:
            return False
        checked += 1
    return checked >= 2


def validate_citations(
    payload: AnswerPayload,
    evidence: Sequence,
    document_title: str = "",
    document_version: str = "",
    document_id: Optional[str] = None,
) -> CitationReport:
    """Verify every citation the model produced against the real evidence."""
    report = CitationReport()
    by_id: Dict[str, object] = {ev.source_id: ev for ev in evidence}
    seen = set()

    for cit in payload.citations:
        key = (cit.source_id, normalize_for_match(cit.quote))
        if key in seen:
            continue
        seen.add(key)
        ev = by_id.get(cit.source_id)
        if ev is None:
            report.rejected.append(
                RejectedCitation(cit.source_id, cit.quote, "unknown_source_id")
            )
            continue
        chunk = ev.chunk
        if document_id and chunk.get("document_id") != document_id:
            report.rejected.append(
                RejectedCitation(cit.source_id, cit.quote, "wrong_document")
            )
            continue
        haystack = normalize_for_match(chunk.get("text", ""))
        needle = normalize_for_match(cit.quote)
        if len(needle) < 12:
            report.rejected.append(
                RejectedCitation(cit.source_id, cit.quote, "quote_too_short")
            )
            continue
        if needle not in haystack:
            # Tolerate a leading/trailing ellipsis the model may have added.
            trimmed = needle.strip(".… ")
            if trimmed and trimmed in haystack:
                needle = trimmed
            elif "|" in needle and _cells_present(trimmed or needle, haystack):
                pass  # table row: all cells verified verbatim above
            else:
                report.rejected.append(
                    RejectedCitation(cit.source_id, cit.quote, "quote_not_in_source")
                )
                continue
        # The chunk is labelled with the page it *starts* on and may continue
        # onto the next one; credit the quote to the page it is actually on.
        page_number, printed_label = resolve_quote_page(chunk, needle)
        report.verified.append(
            VerifiedCitation(
                source_id=cit.source_id,
                quote=cit.quote.strip(),
                page_number=page_number,
                document_id=chunk.get("document_id", ""),
                chunk_id=chunk.get("chunk_id", ""),
                content_type=chunk.get("content_type", "text"),
                section=chunk.get("section"),
                clause=chunk.get("clause"),
                table_id=chunk.get("table_id"),
                printed_page_label=printed_label,
                document_title=document_title or _title_for(chunk),
                document_version=document_version or _version_for(chunk),
                support_score=support_score(cit.quote, payload.answer),
            )
        )
    return report


def _title_for(chunk: Dict) -> str:
    from src import config

    spec = config.DOC_BY_ID.get(chunk.get("document_id", ""))
    return spec.title if spec else ""


def _version_for(chunk: Dict) -> str:
    from src import config

    spec = config.DOC_BY_ID.get(chunk.get("document_id", ""))
    return spec.version_label if spec else ""

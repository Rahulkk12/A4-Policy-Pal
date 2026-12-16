"""Page-level text extraction with layout metadata (PyMuPDF).

Produces *blocks*: paragraph-level units that retain

* physical PDF page number (primary citation key),
* printed page label (secondary metadata),
* bounding box (for visual highlighting),
* detected section heading and clause number,
* content type (``text`` / ``heading`` / ``table``).

Table regions are excluded from text blocks so that table content is
represented exactly once, by :mod:`src.ingestion.table_extractor`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

import fitz

from src.ingestion.pdf_validator import detect_printed_page_label

logger = logging.getLogger(__name__)

# Table-of-contents lines: "Chapter IV – Risk Management ......... 23"
TOC_RE = re.compile(r"[\.\u2026]{3,}\s*\d{0,4}\s*$")
# Strict form used for lines longer than 160 chars: a leader alone is not
# enough - the line must end with a printed page number to be a contents
# entry (body paragraphs ending in "..." are preserved).
TOC_LEADER_PAGE_RE = re.compile(r"[\.\u2026]{3,}\s*\d{1,4}\s*$")

CLAUSE_RE = re.compile(r"^\s*(\d{1,3}[A-Z]?)(?=\.)\s*")


@dataclass
class Block:
    block_id: str
    document_id: str
    page_number: int
    printed_page_label: Optional[str]
    section: Optional[str]
    clause: Optional[str]
    content_type: str
    order: int
    bbox: List[float]
    text: str
    font_size: float = 0.0
    is_heading: bool = False
    line_count: int = 1


def _block_text(b: dict) -> str:
    """Re-join the lines of a raw PyMuPDF block, keeping hard line breaks."""
    lines = []
    for line in b.get("lines", []):
        spans = line.get("spans", [])
        if not spans:
            continue
        txt = "".join(s.get("text", "") for s in spans)
        lines.append(txt)
    return "\n".join(lines).strip()


def _line_sizes(b: dict) -> List[float]:
    out = []
    for line in b.get("lines", []):
        for s in line.get("spans", []):
            t = (s.get("text") or "").strip()
            if t:
                out.append(round(float(s.get("size", 0)), 1))
    return out


def _dominant_size(b: dict) -> float:
    sizes: List[float] = []
    for line in b.get("lines", []):
        for s in line.get("spans", []):
            t = (s.get("text") or "").strip()
            if t:
                sizes.extend([float(s.get("size", 0))] * max(1, len(t) // 3))
    return median(sizes) if sizes else 0.0


def _clean_heading(flat: str) -> str:
    """Strip dot leaders / trailing page numbers from a heading label."""
    flat = re.sub(r"[\s\.\u2026]*\d{0,4}$", "", flat)
    flat = re.sub(r"[\.\u2026]{2,}", " ", flat)
    return " ".join(flat.split())[:160]


def estimate_body_font_size(doc: fitz.Document, sample_pages: int = 12) -> float:
    """Estimate the document's body font size from a page sample."""
    sizes: List[float] = []
    step = max(1, doc.page_count // sample_pages)
    for idx in range(0, doc.page_count, step):
        page = doc[idx]
        try:
            data = page.get_text("dict")
        except Exception:  # pragma: no cover
            continue
        for b in data.get("blocks", []):
            if b.get("type", 0) != 0:
                continue
            text = _block_text(b)
            if len(text) < 40:
                continue
            sizes.extend(_line_sizes(b))
    if not sizes:
        return 10.0
    return float(median(sizes))


def table_rects(page: fitz.Page) -> List[Tuple[float, float, float, float]]:
    """Return bounding boxes of tables detected on the page."""
    rects = []
    try:
        for t in page.find_tables().tables:
            rects.append(tuple(float(v) for v in t.bbox))
    except Exception as exc:  # pragma: no cover
        logger.debug("find_tables failed on page %s: %s", page.number + 1, exc)
    return rects


def _inside_table(bbox: Sequence[float], tables: Sequence[Sequence[float]]) -> bool:
    """True when the block lies (mostly) inside a detected table region."""
    x0, y0, x1, y1 = bbox
    area = max(1.0, (x1 - x0) * (y1 - y0))
    for tx0, ty0, tx1, ty1 in tables:
        ix0, iy0 = max(x0, tx0), max(y0, ty0)
        ix1, iy1 = min(x1, tx1), min(y1, ty1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / area > 0.6:
                return True
    return False


def is_toc_line(text: str) -> bool:
    """True for table-of-contents entries (dot leaders + a printed page number)."""
    flat = " ".join(text.split())
    if len(flat) > 160:
        # A long line can still be a contents entry: it must end with a
        # dot/ellipsis leader AND a printed page number (the strict form of
        # TOC_RE).  Body paragraphs that merely end in "..." or "......"
        # carry no trailing number and are preserved.
        return bool(TOC_LEADER_PAGE_RE.search(flat))
    return bool(TOC_RE.search(flat)) or flat.count(".") >= 8


STRUCTURAL_HEADING_RE = re.compile(
    r"^\s*(Chapter|PART|Part|SECTION|Section|Annexure|Annex|Schedule)\b", re.I
)
SINGLE_LETTER_HEADING_RE = re.compile(r"^\s*[A-Z]\.\s+[A-Z]")
MAX_STRUCTURAL_LEN = 100


def _looks_like_heading(text: str, size: float, body_size: float) -> bool:
    flat = " ".join(text.split())
    if not flat or len(flat) > 160:
        return False
    if is_toc_line(flat):
        return False  # a contents entry is never a section heading
    if not flat[0].isupper():
        return False  # headings start capitalised ("section 7 of the ..." is body text)
    if re.search(r",\s+[a-z]", flat):
        return False  # mid-sentence continuation (", the bank shall ...")
    if re.search(r"\b(19|20)\d{2}\b", flat):
        return False  # sentences quoting an Act/Order with a year
    if flat.endswith(":-") or flat.endswith(","):
        return False
    # Primary signal: the heading is set in a larger font than the body text.
    if size >= body_size * 1.18 and len(flat) < 120:
        return True
    if "\n" in text.strip():
        return False  # multi-line bodies are not headings
    if len(flat) > MAX_STRUCTURAL_LEN:
        # Long sentences that merely *mention* "section 12A of the ... Act"
        # are body text, not headings.
        return False
    if STRUCTURAL_HEADING_RE.match(flat):
        return True
    return bool(SINGLE_LETTER_HEADING_RE.match(flat))


def extract_document_blocks(
    document_id: str,
    path: str,
    doc: Optional[fitz.Document] = None,
) -> List[Block]:
    """Extract ordered text blocks for every page of the document."""
    own_doc = doc is None
    if own_doc:
        doc = fitz.open(path)
    assert doc is not None
    blocks: List[Block] = []
    try:
        body_size = estimate_body_font_size(doc)
        logger.info("%s: body font size ≈ %.1f", document_id, body_size)
        current_section: Optional[str] = None
        current_clause: Optional[str] = None
        for page_index in range(doc.page_count):
            page = doc[page_index]
            page_number = page_index + 1
            printed = detect_printed_page_label(page, page_number)
            try:
                raw = page.get_text("dict")
            except Exception as exc:  # pragma: no cover
                logger.warning("%s page %d text failed: %s", document_id, page_number, exc)
                continue
            tables = table_rects(page)
            order = 0
            for b in raw.get("blocks", []):
                if b.get("type", 0) != 0:
                    continue  # image block
                bbox = [float(v) for v in b.get("bbox", [0, 0, 0, 0])]
                if _inside_table(bbox, tables):
                    continue
                text = _block_text(b)
                if not text or len(text.strip()) < 2:
                    continue
                # Drop running headers/footers that repeat across pages.
                flat = " ".join(text.split())
                size = _dominant_size(b)
                toc = is_toc_line(flat)
                is_heading = False if toc else _looks_like_heading(text, size, body_size)
                clause: Optional[str] = None
                if is_heading:
                    current_section = _clean_heading(flat)
                    current_clause = None
                elif not toc:
                    m = CLAUSE_RE.match(flat)
                    if m:
                        current_clause = m.group(1)
                if toc:
                    ctype = "toc"
                elif is_heading:
                    ctype = "heading"
                else:
                    ctype = "text"
                blocks.append(
                    Block(
                        block_id=f"{document_id}_p{page_number:03d}_b{order:02d}",
                        document_id=document_id,
                        page_number=page_number,
                        printed_page_label=printed,
                        section=current_section,
                        clause=current_clause if not is_heading else None,
                        content_type=ctype,
                        order=order,
                        bbox=[round(v, 2) for v in bbox],
                        text=text,
                        font_size=round(size, 1),
                        is_heading=is_heading,
                        line_count=text.count("\n") + 1,
                    )
                )
                order += 1
    finally:
        if own_doc:
            doc.close()
    return blocks


def blocks_to_dicts(blocks: Sequence[Block]) -> List[Dict]:
    return [asdict(b) for b in blocks]

"""Conservative text normalisation.

Design rule: **never delete information just because it looks repetitive.**
Two kinds of removal happen here, both limited to page furniture:

1. Running headers/footers, removed only when a line is

   * short (<= 160 characters),
   * located in the top or bottom 10% of the page, and
   * repeated verbatim on at least 30% of the document's pages.

2. Page numbers as standalone blocks/lines (added after a release audit
   found them leaking into answers - a stitched answer literally began
   ``"51 * Not required while opening ..."`` because the printed page
   number ``51`` sat between the paragraph and its footnote):

   * a line that is exactly ``Page N of M`` (an unambiguous running
     footer, matched anywhere on the page), and
   * a line that is exactly a bare number (``1``-``4`` digits) **and**
     sits in the header/footer band - body text that happens to be a
     number is never touched.

Everything else - clauses, exceptions, dates, amounts, percentages,
cross-references and footnotes - is preserved byte-for-byte apart from
whitespace normalisation.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

from src.ingestion.pdf_extractor import Block

PAGE_HEIGHT = 842.0  # A4 default; used only as a relative band heuristic
HEADER_BAND = 0.10
FOOTER_BAND = 0.10
MIN_PAGES_FOR_REMOVAL = 4
REPEATED_RATIO = 0.30
MAX_LINE_LEN = 160

_WS_RE = re.compile(r"[ \t\u00a0]+")

# Unambiguous running footers: "Page 7 of 99" as an entire line.
PAGE_LABEL_RE = re.compile(r"^page\s+\d+\s+of\s+\d+$", re.IGNORECASE)
# A printed page number standing alone as an entire line/block.
BARE_PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")


def normalize_space(text: str) -> str:
    """Collapse runs of whitespace without touching line structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    return "\n".join(_WS_RE.sub(" ", ln).rstrip() for ln in text.split("\n"))


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def find_repeated_header_footer_lines(
    blocks: Sequence[Block], page_height: float = PAGE_HEIGHT
) -> Tuple[Dict[str, int], List[str]]:
    """Identify running header/footer lines.

    Returns the set of normalised lines to drop plus a human-readable list of
    what was found (for the ingestion report).
    """
    pages = {b.page_number for b in blocks}
    if len(pages) < MIN_PAGES_FOR_REMOVAL:
        return {}, []
    counts: Dict[str, set] = defaultdict(set)
    for b in blocks:
        y0, y1 = b.bbox[1], b.bbox[3]
        in_band = y0 <= page_height * HEADER_BAND or y1 >= page_height * (1 - FOOTER_BAND)
        if not in_band:
            continue
        lines = [ln for ln in b.text.split("\n") if ln.strip()]
        if len(lines) > 3:
            continue
        for ln in lines:
            if len(ln) > MAX_LINE_LEN:
                continue
            counts[_norm_key(ln)].add(b.page_number)

    threshold = max(MIN_PAGES_FOR_REMOVAL, int(len(pages) * REPEATED_RATIO))
    removed = {k for k, pgs in counts.items() if len(pgs) >= threshold}
    notes = sorted(removed)
    return removed, notes


def _in_page_band(block: Block, page_height: float) -> bool:
    y0, y1 = block.bbox[1], block.bbox[3]
    return y0 <= page_height * HEADER_BAND or y1 >= page_height * (1 - FOOTER_BAND)


def _is_furniture_line(line: str, in_band: bool) -> bool:
    """True for a running ``Page N of M`` footer or a bare page number in the band."""
    stripped = line.strip()
    if not stripped:
        return False
    if PAGE_LABEL_RE.match(stripped):
        return True
    return in_band and bool(BARE_PAGE_NUMBER_RE.match(stripped))


def is_page_furniture(block: Block, page_height: float = PAGE_HEIGHT) -> bool:
    """True when every non-empty line of the block is page furniture."""
    lines = [ln for ln in block.text.split("\n") if ln.strip()]
    if not lines:
        return False
    in_band = _in_page_band(block, page_height)
    return all(_is_furniture_line(ln, in_band) for ln in lines)


def clean_blocks(blocks: Sequence[Block], page_height: float = PAGE_HEIGHT) -> List[Block]:
    """Strip page furniture and running headers/footers; normalise whitespace."""
    removed, _ = find_repeated_header_footer_lines(blocks, page_height)
    out: List[Block] = []
    for b in blocks:
        # A block that is only a printed page number / running label is not
        # content: drop it before anything else can stitch it into an answer.
        if is_page_furniture(b, page_height):
            continue
        in_band = _in_page_band(b, page_height)
        lines = b.text.split("\n")
        kept = [
            ln
            for ln in lines
            if _norm_key(ln) not in removed and not _is_furniture_line(ln, in_band)
        ]
        # If the repeated-footer filter removed everything, keep the original
        # (never lose content); the furniture removal above is deliberate.
        text = "\n".join(kept) if any(k.strip() for k in kept) else b.text
        text = normalize_space(text)
        if not text.strip():
            continue
        if text != b.text:
            b = Block(**{**b.__dict__, "text": text})
        out.append(b)
    return out


def strip_table_artifacts(text: str) -> str:
    """Remove the empty cells / repeated pipes produced by table extraction."""
    lines = []
    for ln in text.split("\n"):
        cells = [c.strip() for c in ln.split("|")]
        cells = [c for c in cells if c]
        lines.append(" ".join(cells))
    return "\n".join(lines).strip()

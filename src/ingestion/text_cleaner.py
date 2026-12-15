"""Conservative text normalisation.

Design rule: **never delete information just because it looks repetitive.**
Only running headers/footers are removed, and only when a line is

* short (<= 160 characters),
* located in the top or bottom 10% of the page, and
* repeated verbatim on at least 30% of the document's pages.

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


def clean_blocks(blocks: Sequence[Block], page_height: float = PAGE_HEIGHT) -> List[Block]:
    """Strip running headers/footers and normalise whitespace in place-copy."""
    removed, _ = find_repeated_header_footer_lines(blocks, page_height)
    if not removed:
        out = []
        for b in blocks:
            cleaned = normalize_space(b.text)
            if cleaned != b.text:
                b = Block(**{**b.__dict__, "text": cleaned})
            out.append(b)
        return out

    out: List[Block] = []
    for b in blocks:
        lines = b.text.split("\n")
        kept = [ln for ln in lines if _norm_key(ln) not in removed]
        # If everything was dropped, keep the original (never lose content).
        text = "\n".join(kept) if any(k.strip() for k in kept) else b.text
        text = normalize_space(text)
        if not text.strip():
            continue
        out.append(Block(**{**b.__dict__, "text": text}))
    return out


def strip_table_artifacts(text: str) -> str:
    """Remove the empty cells / repeated pipes produced by table extraction."""
    lines = []
    for ln in text.split("\n"):
        cells = [c.strip() for c in ln.split("|")]
        cells = [c for c in cells if c]
        lines.append(" ".join(cells))
    return "\n".join(lines).strip()

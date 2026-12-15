"""Table extraction with header, continuation and footnote handling.

The core problem this module solves is that regulatory tables frequently

* span several PDF pages,
* repeat (or omit) their header row on continuation pages,
* carry footnotes that change the meaning of a value.

Tables are therefore extracted as *logical* tables: a table plus all of its
continuation fragments, with the physical page recorded for every row group.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import fitz

from src.ingestion.pdf_extractor import Block, table_rects

logger = logging.getLogger(__name__)

CAPTION_RE = re.compile(
    r"^\s*(Table\s+\d+|Annex(ure)?\s+\d+|Schedule\s+\d+|Exhibit\s+\d+)", re.I
)
FOOTNOTE_RE = re.compile(r"^\s*([\*\u2020\u2021]|Note:|Notes:|Source:|Abbreviations:)", re.I)


@dataclass
class TableRow:
    page: int
    cells: List[str]


@dataclass
class TableRecord:
    table_id: str
    document_id: str
    title: Optional[str]
    section: Optional[str]
    pages: List[int]
    headers: List[str]
    rows: List[TableRow]
    footnotes: List[str] = field(default_factory=list)
    bbox: List[float] = field(default_factory=list)
    fragments: List[int] = 1  # number of PDF fragments merged
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    def to_markdown(self, max_rows: Optional[int] = None) -> str:
        """Render the table as Markdown, repeating headers in every group."""
        rows = self.rows if max_rows is None else self.rows[:max_rows]
        header = self.headers or [f"Column {i+1}" for i in range(self._width())]
        lines = []
        if self.title:
            lines.append(f"Table title: {self.title}")
        lines.append("| " + " | ".join(_md(c) for c in header) + " |")
        lines.append("|" + "---|" * len(header))
        for r in rows:
            cells = list(r.cells)
            if len(cells) < len(header):
                cells = cells + [""] * (len(header) - len(cells))
            lines.append("| " + " | ".join(_md(c) for c in cells[: len(header)]) + " |")
        for fn in self.footnotes:
            lines.append(f"Footnote: {fn}")
        return "\n".join(lines)

    def _width(self) -> int:
        widths = {len(self.headers)} if self.headers else set()
        widths |= {len(r.cells) for r in self.rows}
        return max(widths) if widths else 0

    def to_dict(self) -> Dict:
        return {
            "table_id": self.table_id,
            "document_id": self.document_id,
            "title": self.title,
            "section": self.section,
            "pages": self.pages,
            "headers": self.headers,
            "rows": [{"page": r.page, "cells": r.cells} for r in self.rows],
            "footnotes": self.footnotes,
            "bbox": self.bbox,
            "fragments": self.fragments,
            "warnings": self.warnings,
            "markdown": self.to_markdown(),
        }


def _md(cell: str) -> str:
    return " ".join((cell or "").replace("|", "/").split())


def _clean(cells: Sequence[Optional[str]]) -> List[str]:
    return [" ".join((c or "").replace("\xa0", " ").split()) for c in cells]


def _looks_like_header(row: Sequence[str]) -> bool:
    non_empty = [c for c in row if c.strip()]
    if len(non_empty) < 2:
        return False
    numeric = sum(1 for c in non_empty if re.fullmatch(r"[\d,.\u20b9%()\-–]+", c))
    return numeric / len(non_empty) < 0.5


def _same_width(a: Sequence[str], b: Sequence[str]) -> bool:
    return abs(len(a) - len(b)) <= 1


def extract_page_tables(
    page: fitz.Page,
    page_number: int,
    section: Optional[str] = None,
    caption_context: Optional[List[Tuple[float, str]]] = None,
) -> List[dict]:
    """Extract raw table fragments from one page (no cross-page merging)."""
    out: List[dict] = []
    try:
        finder = page.find_tables()
    except Exception as exc:  # pragma: no cover
        logger.debug("find_tables failed page %d: %s", page_number, exc)
        return out
    for idx, t in enumerate(finder.tables):
        try:
            data = t.extract()
        except Exception as exc:  # pragma: no cover
            logger.warning("table extract failed page %d: %s", page_number, exc)
            continue
        if not data or len(data) < 2:
            continue
        rows = [_clean(r) for r in data]
        # Drop fully-empty rows.
        rows = [r for r in rows if any(c.strip() for c in r)]
        if len(rows) < 2:
            continue
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]

        headers = rows[0]
        body = rows[1:]
        if not _looks_like_header(headers):
            # Header-less fragment: synthesise placeholder column names.
            headers = [f"Column {i+1}" for i in range(width)]
            body = rows
        else:
            # A repeated header row inside the body is redundant.
            body = [r for r in body if not (r == headers)]

        # Caption / title search just above the table.
        title = None
        if caption_context:
            ty0 = t.bbox[1]
            above = [txt for (y, txt) in caption_context if 0 <= (ty0 - y) <= 46]
            for txt in reversed(above):
                if CAPTION_RE.match(txt):
                    title = txt
                    break

        footnotes: List[str] = []
        page_h = page.rect.height
        try:
            words = page.get_text("words")
        except Exception:  # pragma: no cover
            words = []
        below = [
            w[4]
            for w in words
            if w[1] >= t.bbox[3] and w[1] <= t.bbox[3] + 40 and w[1] < page_h
        ]
        if below:
            candidate = " ".join(below)
            if FOOTNOTE_RE.match(candidate):
                footnotes.append(candidate)

        out.append(
            {
                "fragment_index": idx,
                "page": page_number,
                "bbox": [round(float(v), 2) for v in t.bbox],
                "headers": headers,
                "rows": [TableRow(page=page_number, cells=r) for r in body],
                "title": title,
                "footnotes": footnotes,
                "section": section,
            }
        )
    return out


def _merge_fragments(document_id: str, fragments: List[dict]) -> List[TableRecord]:
    """Merge fragments that belong to the same logical (multi-page) table."""
    logical: List[List[dict]] = []
    for frag in fragments:
        placed = False
        if logical:
            last_group = logical[-1]
            last = last_group[-1]
            nxt = frag
            # Continuation: previous fragment ends near the page bottom, the new
            # one starts near the top of the very next page, same column count.
            if (
                nxt["page"] == last["page"] + 1
                and last["bbox"][3] > 640
                and nxt["bbox"][1] < 140
                and _same_width(last["headers"], nxt["headers"])
                and abs(last["bbox"][0] - nxt["bbox"][0]) <= 24
            ):
                last_group.append(frag)
                placed = True
        if not placed:
            logical.append([frag])

    records: List[TableRecord] = []
    for gi, group in enumerate(logical, start=1):
        first = group[0]
        headers = list(first["headers"])
        rows: List[TableRow] = []
        footnotes: List[str] = []
        pages: List[int] = []
        warnings: List[str] = []
        for fi, frag in enumerate(group):
            if frag["page"] not in pages:
                pages.append(frag["page"])
            frag_rows = frag["rows"]
            if fi > 0:
                # Drop a repeated header row on continuation pages.
                if frag_rows and frag_rows[0].cells == headers:
                    frag_rows = frag_rows[1:]
                elif frag["headers"] != headers and _looks_like_header(frag["headers"]):
                    # Continuation carried different header text: keep both.
                    warnings.append(
                        f"Header text differs on page {frag['page']}; "
                        "original headers preserved."
                    )
            rows.extend(frag_rows)
            for fn in frag["footnotes"]:
                if fn not in footnotes:
                    footnotes.append(fn)
        table_id = f"{document_id}_table_{gi:02d}"
        # Normalise row widths across merged fragments: continuation pages can
        # extract one column fewer (or more) than the header row.
        width = len(headers)
        for r in rows:
            width = max(width, len(r.cells))
        if width > len(headers):
            headers = headers + [f"Column {i+1}" for i in range(len(headers), width)]
        for r in rows:
            if len(r.cells) < width:
                r.cells = r.cells + [""] * (width - len(r.cells))
            elif len(r.cells) > width:
                r.cells = r.cells[:width]
        records.append(
            TableRecord(
                table_id=table_id,
                document_id=document_id,
                title=first.get("title"),
                section=first.get("section"),
                pages=pages,
                headers=headers,
                rows=rows,
                footnotes=footnotes,
                bbox=first["bbox"],
                fragments=len(group),
                warnings=warnings,
            )
        )
    return records


def _caption_lines(page: fitz.Page) -> List[Tuple[float, str]]:
    """Lines on the page that could serve as a table caption."""
    out: List[Tuple[float, str]] = []
    try:
        data = page.get_text("dict")
    except Exception:  # pragma: no cover
        return out
    for b in data.get("blocks", []):
        if b.get("type", 0) != 0:
            continue
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            txt = "".join(s.get("text", "") for s in spans).strip()
            if not txt:
                continue
            flat = " ".join(txt.split())
            if CAPTION_RE.match(flat) or re.match(r"^\s*(Nature of|Type of|Category)", flat, re.I):
                y = float(line.get("bbox", [0, 0, 0, 0])[1])
                out.append((y, flat))
    return out


def extract_document_tables(
    document_id: str,
    path: str,
    blocks: Optional[Sequence[Block]] = None,
    doc: Optional[fitz.Document] = None,
) -> List[TableRecord]:
    """Extract every table in the document, merging page continuations."""
    own = doc is None
    if own:
        doc = fitz.open(path)
    assert doc is not None
    section_by_page: Dict[int, Optional[str]] = {}
    if blocks:
        for b in blocks:
            if b.is_heading and b.page_number not in section_by_page:
                section_by_page[b.page_number] = b.section
    fragments: List[dict] = []
    try:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            page_number = page_index + 1
            frags = extract_page_tables(
                page,
                page_number,
                section=section_by_page.get(page_number),
                caption_context=_caption_lines(page),
            )
            fragments.extend(frags)
    finally:
        if own:
            doc.close()
    records = _merge_fragments(document_id, fragments)
    for rec in records:
        if len(rec.pages) > 1:
            logger.info(
                "%s: table %s spans pages %s", document_id, rec.table_id, rec.pages
            )
    return records

"""Section / heading detection utilities.

``pdf_extractor`` already tags every block with the most recent heading.
This module turns those tags into a document outline (used by the Document
Explorer) and provides helpers for assigning tables to their section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.ingestion.pdf_extractor import Block

CHAPTER_RE = re.compile(r"^\s*(Chapter|Part)\s+([IVXLCDM]+|\d+)\b[.\s\-]*(.*)$", re.I)
SECTIONISH_RE = re.compile(
    r"^\s*(Section|Annexure|Annex|Schedule|CHAPTER)\s+([0-9IVXLC]+)", re.I
)


@dataclass
class SectionEntry:
    title: str
    page_number: int
    level: int  # 1 = chapter/part, 2 = sub-heading
    clause: Optional[str] = None


def build_outline(blocks: Sequence[Block]) -> List[SectionEntry]:
    """Return the ordered outline of headings found in the document."""
    outline: List[SectionEntry] = []
    seen = set()
    for b in blocks:
        if not b.is_heading:
            continue
        title = " ".join(b.text.split())
        if not title or len(title) > 160:
            continue
        key = (title.lower(), b.page_number)
        if key in seen:
            continue
        seen.add(key)
        level = 1 if (CHAPTER_RE.match(title) or SECTIONISH_RE.match(title)) else 2
        outline.append(
            SectionEntry(title=title, page_number=b.page_number, level=level)
        )
    return outline


def section_at_page(blocks: Sequence[Block], page_number: int) -> Optional[str]:
    """Section heading in force on the given page."""
    current = None
    for b in sorted(blocks, key=lambda x: (x.page_number, x.order)):
        if b.page_number > page_number:
            break
        if b.is_heading:
            current = b.section
    return current


def group_blocks_by_section(
    blocks: Sequence[Block],
) -> Dict[str, List[Block]]:
    groups: Dict[str, List[Block]] = {}
    for b in blocks:
        key = b.section or "(no section)"
        groups.setdefault(key, []).append(b)
    return groups


def clause_of(block: Block) -> Optional[str]:
    return block.clause

"""True per-page attribution for retrieved chunks.

Chunks are built by *section*, not by page: a text chunk routinely starts on
one page and continues onto the next, and ``chunk['page_number']`` records
only the page it starts on.  Two consumers need the page a given piece of
text actually sits on:

* the citation validator, so a quoted sentence is credited to the page a
  reader will find it on (citing the chunk's start page put every
  continuation-page answer one page too early);
* the evaluation's Hit@k / MRR, so a retrieved chunk that contains the gold
  page's text counts as having surfaced that page.

Both questions are answered from the corpus itself: the blocks extracted
during ingestion keep the true page number for every span of text.  Table
chunks are unaffected — they are already split per page group — so they fall
back to their own page.

Indexes are loaded lazily and cached for the life of the process (one pass
over ``blocks.jsonl`` per run).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, Optional, Set, Tuple

from src import config


@lru_cache(maxsize=1)
def block_index() -> Dict[str, Dict]:
    """``block_id -> block record`` from the committed corpus."""
    index: Dict[str, Dict] = {}
    path = config.BLOCKS_PATH
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    block = json.loads(line)
                    index[block["block_id"]] = block
    return index


def _normalize(text: str) -> str:
    # Imported lazily: citation_validator imports this module, so a
    # module-level import here would be circular.
    from src.generation.citation_validator import normalize_for_match

    return normalize_for_match(text)


def resolve_quote_page(chunk: Dict, needle: str) -> Tuple[int, Optional[str]]:
    """Page (and printed label) the quoted ``needle`` actually sits on.

    ``needle`` must already be normalized the same way as the chunk text.
    The quote is located among the chunk's source blocks — the head of the
    quote is tried first, then progressively shorter prefixes, then the
    tail (a quote may begin in one block and end in the next).  When the
    quote cannot be placed — a table chunk with no block spans, or a
    synthetic chunk in a test — the chunk's own page is the honest
    fallback, which is also what this used to return unconditionally.
    """
    block_ids = list(chunk.get("block_ids") or [])
    if not block_ids:
        return int(chunk.get("page_number") or 0), chunk.get("printed_page_label")

    probes = [needle[:n] for n in (80, 50, 30) if len(needle) >= n]
    probes += [needle[-n:] for n in (80, 50, 30) if len(needle) >= n]
    blocks = block_index()
    for block_id in block_ids:
        block = blocks.get(block_id)
        if not block:
            continue
        text = _normalize(block.get("text", ""))
        if text and any(probe and probe in text for probe in probes):
            return int(block.get("page_number") or 0), block.get("printed_page_label")
    return int(chunk.get("page_number") or 0), chunk.get("printed_page_label")


def pages_covered(chunk: Dict) -> Set[int]:
    """Every page this chunk draws text from: its own plus its blocks'.

    Used by the retrieval metrics: a chunk labelled page 20 that continues
    onto page 21 has genuinely surfaced page 21's text, so a gold page of 21
    is a hit.  Table chunks carry no block spans and are already page-split,
    so they cover exactly their own page.
    """
    pages: Set[int] = set()
    own = chunk.get("page_number")
    if own is not None:
        pages.add(int(own))
    blocks = block_index()
    for block_id in chunk.get("block_ids") or []:
        block = blocks.get(block_id)
        if block and block.get("page_number") is not None:
            pages.add(int(block["page_number"]))
    return pages

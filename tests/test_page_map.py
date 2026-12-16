"""Regression tests for true per-page attribution (src/utils/page_map.py).

A chunk is labelled with the page it starts on and may continue onto the
next page.  Before these checks existed, citations inherited the start-page
label — so an answer quoted from a continuation page was cited one page too
early — and Hit@k only consulted that same label.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from src import config
from src.utils.page_map import pages_covered, resolve_quote_page

# Synthetic index: block b11 sits on page 11, b12 on page 12.
FAKE_BLOCKS = {
    "b11": {
        "block_id": "b11",
        "page_number": 11,
        "printed_page_label": "11",
        "text": "The bank shall identify the customer and verify their identity "
                "using reliable and independent sources of identification.",
    },
    "b12": {
        "block_id": "b12",
        "page_number": 12,
        "printed_page_label": "12",
        "text": "(via) 2‘Debit Hold’ means not allowing any debit from a bank "
                "account, or an amount placed under hold.",
    },
}


def _chunk() -> dict:
    """A chunk labelled page 11 that continues onto page 12."""
    return {
        "chunk_id": "test_spanning",
        "document_id": "rbi_kyc",
        "page_number": 11,
        "printed_page_label": "11",
        "content_type": "text",
        "block_ids": ["b11", "b12"],
        "text": FAKE_BLOCKS["b11"]["text"] + " " + FAKE_BLOCKS["b12"]["text"],
    }


def _with_index():
    return patch("src.utils.page_map.block_index", return_value=FAKE_BLOCKS)


def test_quote_on_continuation_page_gets_that_page() -> None:
    with _with_index():
        page, label = resolve_quote_page(
            _chunk(), "means not allowing any debit from a bank account"
        )
    assert page == 12, "quoted text sits on page 12, not the chunk's page 11"
    assert label == "12"


def test_quote_on_start_page_keeps_start_page() -> None:
    with _with_index():
        page, _ = resolve_quote_page(
            _chunk(), "identify the customer and verify their identity"
        )
    assert page == 11


def test_chunk_without_blocks_falls_back_to_its_own_page() -> None:
    chunk = {
        "chunk_id": "table_chunk", "page_number": 50, "printed_page_label": "50",
        "block_ids": [], "content_type": "table",
    }
    with _with_index():
        page, label = resolve_quote_page(chunk, "any quote at all")
    assert (page, label) == (50, "50")


def test_unresolvable_quote_falls_back_to_chunk_page() -> None:
    """A quote matching no block must not invent a page."""
    with _with_index():
        page, _ = resolve_quote_page(_chunk(), "text that appears nowhere in blocks")
    assert page == 11


def test_pages_covered_includes_continuation_page() -> None:
    with _with_index():
        covered = pages_covered(_chunk())
    assert {11, 12} <= covered, f"expected both pages, got {covered}"


def test_table_chunk_covers_only_its_own_page() -> None:
    chunk = {
        "chunk_id": "rbi_kyc_p050_01_group_01", "page_number": 50,
        "block_ids": [], "content_type": "table",
    }
    with _with_index():
        assert pages_covered(chunk) == {50}


def test_real_corpus_resolves_definition_to_its_true_page() -> None:
    """Integration: the real 'Debit Hold' definition is on PDF page 12.

    The corpus chunk that carries the definition is labelled with its START
    page (11 or, after re-packing, 12); a citation of that sentence must be
    credited to page 12, where PyMuPDF finds it in the raw PDF.  The chunk is
    located by CONTENT, not by id: chunk ids are index-derived and shift when
    the corpus is re-ingested.
    """
    if not config.BLOCKS_PATH.exists():
        import pytest

        pytest.skip("processed corpus not built")

    from src.generation.citation_validator import normalize_for_match

    needle = normalize_for_match(
        "‘Debit Hold’ means not allowing any debit from a bank account"
    )
    probe = needle[:60]
    target = None
    with config.CHUNKS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            chunk = json.loads(line)
            if probe in normalize_for_match(chunk.get("text", "")):
                target = chunk
                break
    assert target is not None, "expected definition chunk missing from corpus"
    assert target["page_number"] <= 12, (
        f"definition chunk must start on/before its content page, "
        f"got {target['page_number']}"
    )

    page, _ = resolve_quote_page(target, needle)
    assert page == 12, f"definition must be credited to page 12, got {page}"

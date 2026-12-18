"""Table extraction tests: headers, values, continuations, markdown."""

from __future__ import annotations

import json
import re

import pytest

from src import config


def _load_tables() -> list[dict]:
    if not config.TABLES_PATH.exists():
        return []
    with config.TABLES_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_chunks() -> list[dict]:
    if not config.CHUNKS_PATH.exists():
        return []
    with config.CHUNKS_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


TABLES = _load_tables()
CHUNKS = _load_chunks()

pytestmark = pytest.mark.skipif(not TABLES, reason="corpus not built")


def test_tables_exist_for_multiple_documents() -> None:
    docs = {t["document_id"] for t in TABLES}
    assert len(docs) >= 3, f"tables found only in {docs}"
    assert len(TABLES) >= 20


def test_every_table_has_headers_and_rows() -> None:
    for t in TABLES:
        assert t["headers"], f"{t['table_id']} has no headers"
        assert t["rows"], f"{t['table_id']} has no rows"
        width = len(t["headers"])
        for r in t["rows"]:
            assert len(r["cells"]) == width, (
                f"{t['table_id']} row width {len(r['cells'])} != header width {width}"
            )
            assert any(c.strip() for c in r["cells"])


def test_table_page_numbers_are_physical_pdf_pages() -> None:
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    page_limits = {
        d["document_id"]: d["pdf_page_count"] for d in manifest["documents"]
    }
    for t in TABLES:
        assert t["pages"], t["table_id"]
        assert all(isinstance(p, int) and p >= 1 for p in t["pages"])
        assert all(p <= page_limits[t["document_id"]] for p in t["pages"])


def test_continuation_tables_are_merged() -> None:
    merged = [t for t in TABLES if len(t["pages"]) > 1]
    assert merged, "expected multi-page continuation tables"
    for t in merged:
        pages = t["pages"]
        assert pages == sorted(pages)
        assert pages[-1] - pages[0] + 1 <= len(pages) + 1, (
            f"{t['table_id']} has non-contiguous pages {pages}"
        )


def test_known_regulatory_values_survive_extraction() -> None:
    """Spot-check real values from the RBI Responsible Business Conduct Directions."""
    blob = json.dumps(TABLES)
    # Basic savings deposit account balance limits (RBI RBC Directions).
    assert "BSBD" in blob or "5,000" in blob, "expected the BSBD liability table"
    # Zero-liability / customer liability timing table.
    assert "Zero liability" in blob, "expected the fraudulent-transaction liability table"


def test_table_chunks_repeat_headers() -> None:
    table_chunks = [c for c in CHUNKS if c["content_type"] == "table"]
    assert len(table_chunks) >= 100
    for c in table_chunks:
        assert c["table_id"], f"{c['chunk_id']} missing table_id"
        assert "Table headers:" in c["text"], (
            f"{c['chunk_id']} does not repeat its column headers"
        )
        assert c["page_number"] >= 1


def test_no_table_row_is_split_from_its_cells() -> None:
    for c in (c for c in CHUNKS if c["content_type"] == "table"):
        rows = [
            ln
            for ln in c["text"].split("\n")
            if ln.startswith("|")
            and not re.fullmatch(r"\|[\s:|-]+\|", ln)
        ]
        # A chunk may hold one data row; the repeated header is also stored in
        # the preceding ``Table headers:`` field, not necessarily as a row.
        assert rows, f"{c['chunk_id']} contains no complete rows"
        for ln in rows:
            assert ln.count("|") >= 3, f"{c['chunk_id']} has a truncated row: {ln!r}"

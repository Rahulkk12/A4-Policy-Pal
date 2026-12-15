"""Chunking tests: metadata, determinism, token limits, table integrity."""

from __future__ import annotations

import json

import pytest

from src import config
from src.ingestion.chunk_builder import (
    TokenCounter,
    build_baseline_chunks,
    build_structured_chunks,
)
from src.ingestion.pdf_extractor import Block
from src.ingestion.table_extractor import TableRecord, TableRow


def _block(i: int, text: str, page: int = 1, section="Chapter I - Preliminary",
           clause=None, ctype="text") -> Block:
    return Block(
        block_id=f"doc_p{page:03d}_b{i:02d}",
        document_id="doc",
        page_number=page,
        printed_page_label=str(page),
        section=section,
        clause=clause,
        content_type=ctype,
        order=i,
        bbox=[72, 100, 520, 140],
        text=text,
        font_size=12.0,
        is_heading=(ctype == "heading"),
        line_count=1,
    )


@pytest.fixture(scope="module")
def counter() -> TokenCounter:
    return TokenCounter()


PARAGRAPHS = [
    "1. The bank shall frame a customer acceptance policy with the approval of the Board.",
    "2. The policy shall provide for satisfactory evidence of identity and address proof.",
    "3. No account shall be opened where the customer provides incomplete documentation.",
    "4. The bank shall apply a risk-based approach to customer due diligence.",
    "5. Enhanced due diligence shall be applied for high-risk customers.",
    "6. Periodic updating of customer identification data shall be carried out.",
]


def _blocks() -> list[Block]:
    out = [_block(0, "Chapter I - Preliminary", ctype="heading")]
    for i, p in enumerate(PARAGRAPHS, start=1):
        out.append(_block(i, p, clause=str(i)))
    return out


def _table() -> TableRecord:
    return TableRecord(
        table_id="doc_table_01",
        document_id="doc",
        title="Table 1: Liability",
        section="Chapter II - Customer Service",
        pages=[1],
        headers=["Time taken to report", "Customer's liability"],
        rows=[
            TableRow(page=1, cells=["Within three working days", "Zero liability"]),
            TableRow(page=1, cells=["Within four to seven working days", "Transaction value"]),
            TableRow(page=1, cells=["Beyond seven working days", "As per bank policy"]),
        ],
        footnotes=["Zero liability applies where no contributory negligence exists."],
        bbox=[72, 300, 520, 500],
    )


# --------------------------------------------------------------------------
def test_baseline_chunks_have_metadata(counter: TokenCounter) -> None:
    chunks = build_baseline_chunks("doc", _blocks(), counter=counter)
    assert chunks, "no chunks produced"
    for c in chunks:
        assert c.chunk_id and c.chunk_id.startswith("doc_")
        assert c.document_id == "doc"
        assert c.page_number >= 1
        assert c.method == "baseline"
        assert c.text.strip()
        assert c.tokens > 0


def test_baseline_chunk_ids_are_deterministic(counter: TokenCounter) -> None:
    a = [c.chunk_id for c in build_baseline_chunks("doc", _blocks(), counter=counter)]
    b = [c.chunk_id for c in build_baseline_chunks("doc", _blocks(), counter=counter)]
    assert a == b


def test_structured_chunks_preserve_clauses_and_numbers(counter: TokenCounter) -> None:
    chunks = build_structured_chunks("doc", _blocks(), [_table()], counter=counter)
    text = "\n".join(c.text for c in chunks)
    for p in PARAGRAPHS:
        assert p in text, f"paragraph lost during chunking: {p[:40]}"
    assert "Board" in text and "high-risk" in text


def test_structured_text_chunks_respect_token_budget(counter: TokenCounter) -> None:
    blocks = [_block(0, "Chapter I - Preliminary", ctype="heading")]
    for i in range(60):
        blocks.append(_block(i + 1, PARAGRAPHS[i % len(PARAGRAPHS)] * 3, clause=str(i)))
    chunks = build_structured_chunks("doc", blocks, [], counter=counter)
    over = [c for c in chunks if c.tokens > config.STRUCTURED_CHUNK_MAX + 40]
    assert not over, f"{len(over)} chunks exceed the budget: {[c.tokens for c in over]}"


def test_table_chunk_repeats_headers_and_keeps_rows(counter: TokenCounter) -> None:
    chunks = build_structured_chunks("doc", _blocks(), [_table()], counter=counter)
    tables = [c for c in chunks if c.content_type == "table"]
    assert len(tables) == 1
    c = tables[0]
    assert "Time taken to report" in c.text
    assert "Customer's liability" in c.text
    assert "Within three working days" in c.text
    assert "Zero liability" in c.text
    assert "Footnote:" in c.text
    assert c.table_id == "doc_table_01"
    assert c.page_number == 1


def test_large_table_is_split_into_row_groups(counter: TokenCounter) -> None:
    rows = [
        TableRow(page=1, cells=[f"Category {i}", f"Value {i}", "Mandatory"])
        for i in range(40)
    ]
    table = TableRecord(
        table_id="doc_table_02",
        document_id="doc",
        title=None,
        section="Chapter III",
        pages=[1],
        headers=["Category", "Value", "Status"],
        rows=rows,
    )
    chunks = build_structured_chunks("doc", _blocks(), [table], counter=counter)
    groups = [c for c in chunks if c.table_id == "doc_table_02"]
    assert len(groups) > 1, "large table should be split into row groups"
    # every row appears exactly once across the groups
    joined = "\n".join(c.text for c in groups)
    for i in range(40):
        assert joined.count(f"| Category {i} |") == 1
    # headers repeated in every group
    for g in groups:
        assert "Category" in g.text and "Status" in g.text


def test_toc_blocks_are_excluded(counter: TokenCounter) -> None:
    blocks = [
        _block(0, "Chapter IV - Risk Management ........ 23", ctype="toc"),
        _block(1, "The bank shall maintain records for ten years.", ctype="text"),
    ]
    chunks = build_structured_chunks("doc", blocks, [], counter=counter)
    joined = "\n".join(c.text for c in chunks)
    assert "Risk Management ........" not in joined
    assert "ten years" in joined


def test_corpus_chunks_have_stable_ids() -> None:
    if not config.CHUNKS_PATH.exists():
        pytest.skip("corpus not built")
    with config.CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    for c in chunks:
        assert c["document_id"] in {d.document_id for d in config.DOCUMENTS}
        assert c["page_number"] >= 1
        assert c["content_type"] in {"text", "table"}
        assert c["method"] == "structured"

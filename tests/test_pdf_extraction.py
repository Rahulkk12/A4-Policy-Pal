"""Tests for PDF validation and text extraction (real downloaded PDFs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config
from src.ingestion.pdf_validator import detect_printed_page_label, validate_pdf

RAW = config.RAW_DIR


def _available_docs() -> list[str]:
    return [
        d.document_id
        for d in config.DOCUMENTS
        if (RAW / f"{d.document_id}.pdf").exists()
    ]


pytestmark = pytest.mark.skipif(
    not _available_docs(),
    reason="raw PDFs not downloaded (run: python -m scripts.setup_data)",
)


@pytest.mark.parametrize("document_id", [d.document_id for d in config.DOCUMENTS])
def test_pdf_is_valid(document_id: str) -> None:
    path = RAW / f"{document_id}.pdf"
    if not path.exists():
        pytest.skip(f"{document_id}.pdf not present")
    rep = validate_pdf(path)
    assert rep.valid, rep.errors
    assert rep.page_count >= 5
    assert rep.mean_chars_per_page > 400, "document looks scanned/empty"


def test_manifest_records_all_documents() -> None:
    if not config.MANIFEST_PATH.exists():
        pytest.skip("manifest not built")
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    ids = {d["document_id"] for d in manifest["documents"]}
    assert ids == {d.document_id for d in config.DOCUMENTS}
    for entry in manifest["documents"]:
        assert entry["sha256_checksum"] and len(entry["sha256_checksum"]) == 64
        assert entry["pdf_page_count"] >= 5
        if config.DOC_BY_ID[entry["document_id"]].direct_pdf_url:
            assert entry["direct_pdf_url"].lower().endswith(".pdf")
            assert entry["official_landing_page"].startswith("https://")
        else:
            assert entry["version_status"] == "uploaded-local-unverified"
            assert not entry["direct_pdf_url"]


def test_blocks_file_has_page_metadata() -> None:
    path = config.BLOCKS_PATH
    if not path.exists():
        pytest.skip("corpus not built")
    with path.open(encoding="utf-8") as fh:
        blocks = [json.loads(line) for line in fh if line.strip()]
    assert len(blocks) > 5000
    for b in blocks[:500]:
        assert b["page_number"] >= 1
        assert b["document_id"] in {d.document_id for d in config.DOCUMENTS}
        assert b["content_type"] in {"text", "heading", "toc"}
        assert b["block_id"].startswith(b["document_id"])
    # Every document must produce meaningful text.
    per_doc = {}
    for b in blocks:
        per_doc.setdefault(b["document_id"], []).append(len(b["text"]))
    for doc_id, sizes in per_doc.items():
        assert sum(sizes) > 1000, f"{doc_id} produced almost no text"


def test_toc_lines_are_not_headings() -> None:
    path = config.BLOCKS_PATH
    if not path.exists():
        pytest.skip("corpus not built")
    with path.open(encoding="utf-8") as fh:
        blocks = [json.loads(line) for line in fh if line.strip()]
    toc = [b for b in blocks if b["content_type"] == "toc"]
    assert toc, "expected table-of-contents entries to be detected"
    assert all(not b["is_heading"] for b in toc)
    assert all("...." not in b["section"] for b in blocks if b["section"])


def test_printed_page_label_detection() -> None:
    import fitz

    path = RAW / "sebi_ia.pdf"
    if not path.exists():
        pytest.skip("sebi_ia.pdf not present")
    doc = fitz.open(path)
    try:
        label = detect_printed_page_label(doc[4], 5)
        assert label == "5", f"expected printed page 5, got {label!r}"
    finally:
        doc.close()

from __future__ import annotations

import fitz
import pytest

from src.utils.pdf_highlight import highlighted_page_pdf


def _source_pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "The bank shall provide a written notice.")
    output = document.tobytes()
    document.close()
    return output


def test_highlighted_pdf_contains_annotation_on_cited_page() -> None:
    highlighted = highlighted_page_pdf(
        _source_pdf(), 1, "The bank shall provide a written notice."
    )
    document = fitz.open(stream=highlighted, filetype="pdf")
    try:
        assert document.page_count == 1
        assert list(document[0].annots())
    finally:
        document.close()


def test_highlight_table_citation_searches_cells_individually() -> None:
    source = fitz.open()
    page = source.new_page()
    page.insert_text((72, 72), "Customer | Maximum liability")
    page.insert_text((72, 100), "Report within four days | Zero")
    raw = source.tobytes()
    source.close()

    highlighted = highlighted_page_pdf(
        raw,
        1,
        "| Customer | Maximum liability | Report within four days | Zero |",
    )
    document = fitz.open(stream=highlighted, filetype="pdf")
    try:
        assert list(document[0].annots())
    finally:
        document.close()


def test_missing_source_passage_is_reported() -> None:
    with pytest.raises(ValueError, match="could not be located"):
        highlighted_page_pdf(_source_pdf(), 1, "A passage not present in the PDF.")


def test_invalid_citation_page_is_rejected() -> None:
    with pytest.raises(ValueError, match="has 1 pages"):
        highlighted_page_pdf(_source_pdf(), 2, "The bank shall provide notice.")

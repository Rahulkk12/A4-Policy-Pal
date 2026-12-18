"""Create a one-page source PDF with a verified passage highlighted."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import List, Union

import fitz


PdfSource = Union[Path, bytes]


def _search_terms(quote: str) -> List[str]:
    if "|" in quote:
        terms = [part.strip() for part in quote.split("|")]
    else:
        terms = [quote.strip()]
        terms.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", quote)
            if len(sentence.strip()) >= 24
        )
    return list(dict.fromkeys(term for term in terms if len(term) >= 12))


def highlighted_page_pdf(source: PdfSource, page_number: int, quote: str) -> bytes:
    """Return the cited page as a PDF with the matching quote highlighted.

    Page numbers are one-based physical PDF pages, matching the citation UI.
    For table citations, each substantial cell is highlighted separately.
    """
    if page_number < 1:
        raise ValueError("PDF page numbers must be positive")
    if not quote.strip():
        raise ValueError("A verified citation quote is required")

    document = fitz.open(stream=source, filetype="pdf") if isinstance(source, bytes) else fitz.open(source)
    try:
        if page_number > document.page_count:
            raise ValueError(
                f"PDF has {document.page_count} pages; citation refers to page {page_number}"
            )
        page = document[page_number - 1]
        matches = []
        seen = set()
        for term in _search_terms(quote):
            for rect in page.search_for(term):
                key = tuple(round(value, 1) for value in rect)
                if key not in seen:
                    seen.add(key)
                    matches.append(rect)
            if matches and "|" not in quote:
                break
        if not matches:
            raise ValueError(
                f"The cited passage could not be located on PDF page {page_number}"
            )

        page.add_highlight_annot(matches)
        document.select([page_number - 1])
        output = io.BytesIO()
        document.save(output, garbage=3, deflate=True)
        return output.getvalue()
    finally:
        document.close()

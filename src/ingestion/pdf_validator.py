"""PDF integrity validation helpers."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import fitz

logger = logging.getLogger(__name__)

MIN_PAGES = 5
MIN_MEAN_CHARS = 400


@dataclass
class ValidationReport:
    path: str
    valid: bool
    page_count: int = 0
    encrypted: bool = False
    needs_pass: bool = False
    mean_chars_per_page: float = 0.0
    empty_pages: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def validate_pdf(path: Path) -> ValidationReport:
    """Open the PDF and report basic usability problems."""
    rep = ValidationReport(path=str(path), valid=True)
    if not path.exists():
        rep.valid = False
        rep.errors.append("File does not exist.")
        return rep
    if path.stat().st_size < 1024:
        rep.valid = False
        rep.errors.append("File is smaller than 1 KiB.")
        return rep
    head = path.open("rb").read(8)
    if not head.startswith(b"%PDF"):
        rep.valid = False
        rep.errors.append("File does not start with the %PDF magic bytes (probably HTML).")
        return rep

    try:
        doc = fitz.open(path)
    except Exception as exc:  # noqa: BLE001
        rep.valid = False
        rep.errors.append(f"PyMuPDF could not open the file: {exc}")
        return rep

    try:
        rep.page_count = doc.page_count
        rep.encrypted = bool(doc.is_encrypted)
        rep.needs_pass = bool(doc.needs_pass)
        if rep.needs_pass:
            rep.valid = False
            rep.errors.append("PDF requires a password.")
        if rep.page_count < MIN_PAGES:
            rep.warnings.append(f"Only {rep.page_count} pages (expected at least {MIN_PAGES}).")

        char_counts = []
        for idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            char_counts.append(len(text.strip()))
            if len(text.strip()) < 30:
                rep.empty_pages.append(idx + 1)
        rep.mean_chars_per_page = (
            sum(char_counts) / len(char_counts) if char_counts else 0.0
        )
        if rep.mean_chars_per_page < MIN_MEAN_CHARS:
            rep.warnings.append(
                f"Low mean text density ({rep.mean_chars_per_page:.0f} chars/page); "
                "the PDF may be scanned and require OCR."
            )
        if rep.empty_pages:
            shown = ", ".join(str(p) for p in rep.empty_pages[:10])
            rep.warnings.append(
                f"{len(rep.empty_pages)} page(s) with almost no extractable text: {shown}"
            )
    finally:
        doc.close()

    if rep.errors:
        rep.valid = False
    return rep


def detect_printed_page_label(page: fitz.Page, page_number: int) -> str | None:
    """Best-effort extraction of the *printed* page number.

    Looks for ``Page 12 of 99`` (SEBI) or a bare page number in the page
    footer/header area.  Returns ``None`` when nothing plausible is found.
    """
    try:
        words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, word_no
    except Exception:  # pragma: no cover
        return None
    if not words:
        return None
    height = page.rect.height
    # Only consider text in the top 8% or bottom 8% of the page.
    candidates = [
        w for w in words if w[1] < height * 0.08 or w[3] > height * 0.92
    ]
    # Join nearby words on the same line to catch "Page 12 of 99".
    line_texts = {}
    for w in candidates:
        key = round(w[1], 0)
        line_texts.setdefault(key, []).append((w[0], w[4]))
    ordered = sorted(line_texts.items())
    for _, parts in ordered:
        text = " ".join(t for _, t in sorted(parts))
        m = re.search(r"\bPage\s+(\d+)\s+of\s+\d+\b", text, flags=re.I)
        if m:
            return m.group(1)
    for _, parts in ordered:
        text = " ".join(t for _, t in sorted(parts))
        m = re.fullmatch(r"\s*(\d{1,4})\s*", text)
        if m and 1 <= int(m.group(1)) <= 5000:
            # Guard against a stray number that matches the physical page.
            return m.group(1)
    return None

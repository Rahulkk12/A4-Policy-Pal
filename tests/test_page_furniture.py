"""Page furniture must never reach chunk text (and thus never an answer).

Guards the reproduced artefact: the extractive answer began
``"51 * Not required while opening ..."`` because the printed page number
``51`` sat between a paragraph and its footnote inside the chunk text, and
333 chunks carried bare page-number lines / ``Page N of M`` footers.
"""

from __future__ import annotations

from src.ingestion.pdf_extractor import Block, is_toc_line
from src.ingestion.text_cleaner import clean_blocks, is_page_furniture

FOOTER_BBOX = [0.0, 800.0, 500.0, 820.0]   # bottom 10% of an A4 page
BODY_BBOX = [0.0, 300.0, 500.0, 340.0]     # middle of the page


def _block(text: str, bbox=FOOTER_BBOX, **kw) -> Block:
    defaults = dict(
        block_id="d_p001_b00",
        document_id="d",
        page_number=1,
        printed_page_label=None,
        section=None,
        clause=None,
        content_type="text",
        order=0,
        text=text,
    )
    defaults.update(kw)
    return Block(bbox=list(bbox), **defaults)


# ---------------------------------------------------------------- furniture

def test_bare_page_number_in_footer_band_is_furniture() -> None:
    assert is_page_furniture(_block("51"))


def test_bare_number_in_body_is_not_furniture() -> None:
    # Body text that happens to be a number must survive.
    assert not is_page_furniture(_block("51", bbox=BODY_BBOX))


def test_page_n_of_m_label_is_furniture_anywhere() -> None:
    assert is_page_furniture(_block("Page 13 of 291", bbox=BODY_BBOX))
    assert is_page_furniture(_block("Page 7 of 99"))


def test_normal_text_is_not_furniture() -> None:
    assert not is_page_furniture(_block("The bank shall obtain certified copies."))


def test_clean_blocks_drops_furniture_blocks() -> None:
    blocks = [
        _block("51", order=0),
        _block("The bank shall obtain certified copies.", order=1, bbox=BODY_BBOX),
        _block("Page 9 of 99", order=2, bbox=BODY_BBOX),
    ]
    out = clean_blocks(blocks)
    texts = [b.text for b in out]
    assert texts == ["The bank shall obtain certified copies."]


def test_clean_blocks_strips_furniture_lines_inside_mixed_blocks() -> None:
    # A multi-line block carrying its running label on one line.
    b = _block("Master Circular\n\nPage 2 of 99\n\nviolations", bbox=BODY_BBOX)
    out = clean_blocks([b])
    assert len(out) == 1
    assert "Page 2 of 99" not in out[0].text
    assert "Master Circular" in out[0].text
    assert "violations" in out[0].text


def test_clean_blocks_keeps_body_numbers_and_normalises() -> None:
    b = _block("Section 12 applies  \u00a0 from 2024.", bbox=BODY_BBOX)
    out = clean_blocks([b])
    assert out[0].text == "Section 12 applies from 2024."


def test_clean_blocks_preserves_block_metadata() -> None:
    b = _block("Some content.", bbox=BODY_BBOX, section="Chapter VI", clause="23")
    out = clean_blocks([b])
    assert out[0].section == "Chapter VI"
    assert out[0].clause == "23"
    assert out[0].block_id == "d_p001_b00"


# --------------------------------------------------------------- TOC lines

def test_long_toc_line_with_leader_and_page_number_is_toc() -> None:
    # The real leaked contents line from rbi_kyc page 1 (176 chars).
    line = (
        "Chapter IX – Requirements/obligations under International Agreements "
        "- Communications from International Agencies "
        "........................................................... 56"
    )
    assert len(line) > 160
    assert is_toc_line(line)


def test_long_body_line_ending_in_dots_is_not_toc() -> None:
    # Real sebi_lodr body paragraph (314 chars) that ends in "......" with
    # no page number: it must not be misclassified as a contents entry
    # (content loss otherwise).
    line = (
        "down in the applicable accounting standards and other accounting "
        "principles generally accepted in India of the net profit/loss87 and "
        "other comprehensive income and other financial information for the "
        "quarter ended ......(date of the quarter end) as well as the year to "
        "date results for the period from ...to ......"
    )
    assert len(line) > 160
    assert not is_toc_line(line)


def test_short_toc_line_behaviour_unchanged() -> None:
    assert is_toc_line("Chapter I – Introduction ........ 3")
    assert not is_toc_line("The bank shall obtain certified copies of documents.")

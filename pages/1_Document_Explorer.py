"""Document Explorer: provenance, structure and extracted content per PDF."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import config
from src.ui import (
    load_manifest,
    load_outline,
    load_tables,
    page_header,
)

st.set_page_config(page_title="Document Explorer", page_icon="🗂️", layout="wide")


def _manifest_doc(manifest: dict, doc_id: str) -> dict:
    for d in manifest.get("documents", []):
        if d.get("document_id") == doc_id:
            return d
    return {}


def _provenance(doc: dict, spec) -> None:
    st.markdown("#### Provenance and version")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Official title**  \n{doc.get('official_title', spec.title)}")
        st.markdown(f"**Publisher**  \n{doc.get('publisher', spec.publisher)}")
        st.markdown(
            f"**Original publication**  \n{doc.get('original_publication_date', '—')}"
        )
        st.markdown(
            f"**Latest revision**  \n{doc.get('latest_revision_date', '—')}"
        )
        st.markdown(
            f"**Version status**  \n`{doc.get('version_status', '—')}`"
        )
    with right:
        st.markdown(
            "**Landing page**  \n"
            + (
                doc.get("official_landing_page")
                or "Not supplied for this local PDF"
            )
        )
        st.markdown(
            "**Direct PDF**  \n"
            + (
                doc.get("direct_pdf_url")
                or "Not supplied for this local PDF"
            )
        )
        st.markdown(f"**Downloaded**  \n{doc.get('download_timestamp', '—')}")
        st.markdown(f"**PDF pages**  \n{doc.get('pdf_page_count', '—')}")
        size = doc.get("size_bytes")
        st.markdown(
            f"**File size**  \n{size/1024:,.0f} KiB" if size else "**File size**  \n—"
        )

    sha = doc.get("sha256_checksum", "")
    if sha:
        st.markdown(f"**SHA-256**  \n`{sha}`")
    warnings = doc.get("parsing_warnings") or []
    if warnings:
        with st.expander(f"{len(warnings)} parsing warning(s)"):
            for w in warnings:
                st.warning(w)
    ocr = (doc.get("extraction") or {}).get("ocr_pages") or []
    if ocr:
        st.info(f"OCR was used on pages: {ocr}")
    else:
        st.caption("All pages were text-native; no OCR was required.")


def _extraction(doc: dict) -> None:
    ex = doc.get("extraction") or {}
    if not ex:
        return
    st.markdown("#### Extraction results")
    cols = st.columns(4)
    cols[0].metric("Text blocks", f"{ex.get('blocks', 0):,}")
    cols[1].metric("Tables", f"{ex.get('tables', 0):,}")
    cols[2].metric("Structured chunks", f"{ex.get('chunks_structured', 0):,}")
    cols[3].metric("Baseline chunks", f"{ex.get('chunks_baseline', 0):,}")


def _outline(doc_id: str) -> None:
    outline = load_outline().get(doc_id, [])
    if not outline:
        return
    st.markdown(f"#### Detected structure ({len(outline)} headings)")
    df = pd.DataFrame(outline)
    df = df.rename(columns={"page_number": "page", "level": "level"})
    st.dataframe(df, width="stretch", height=320, hide_index=True)


def _tables(doc_id: str) -> None:
    tables = [t for t in load_tables() if t.get("document_id") == doc_id]
    st.markdown(f"#### Extracted tables ({len(tables)})")
    if not tables:
        st.caption("No tables were detected in this document.")
        return
    picker = st.selectbox(
        "Table",
        options=range(len(tables)),
        format_func=lambda i: (
            f"{tables[i]['table_id']} — pages "
            f"{tables[i].get('pages')} "
            f"({len(tables[i].get('rows', []))} rows)"
        ),
    )
    t = tables[picker]
    rows = t.get("rows", [])
    headers = t.get("headers") or []
    preview = pd.DataFrame(
        [r.get("cells", []) for r in rows[:60]], columns=headers or None
    )
    st.dataframe(preview, width="stretch", height=340)
    st.caption(
        f"Pages {t.get('pages')} · extracted with PyMuPDF `find_tables`, "
        "continuation rows merged across page breaks."
    )


def _chunks(doc_id: str) -> None:
    from src.pipeline import load_jsonl

    chunks = load_jsonl(config.CHUNKS_PATH)
    mine = [c for c in chunks if c["document_id"] == doc_id]
    st.markdown(f"#### Structured chunks ({len(mine)})")

    types = sorted({c.get("content_type", "text") for c in mine})
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        sel_types = st.multiselect("Content type", types, default=types)
    with c2:
        pages = [c.get("page_number", 0) for c in mine]
        lo, hi = st.slider("Pages", min(pages), max(pages), (min(pages), max(pages)))
    with c3:
        needle = st.text_input("Contains", "")

    picked = [
        c
        for c in mine
        if c.get("content_type", "text") in sel_types
        and lo <= c.get("page_number", 0) <= hi
        and (needle.lower() in c.get("text", "").lower() if needle else True)
    ]
    st.caption(f"{len(picked)} chunk(s) match")
    if not picked:
        return
    page = st.number_input(
        "Chunk", min_value=0, max_value=len(picked) - 1, value=0, step=1
    )
    c = picked[int(page)]
    st.markdown(
        f"**`{c['chunk_id']}`** — page {c.get('page_number')} · "
        f"{c.get('content_type')} · "
        f"{c.get('section') or 'no section'} · "
        f"{len(c.get('text', '').split())} words"
    )
    st.text_area("Text", c.get("text", ""), height=260, disabled=True)


def main() -> None:
    page_header(
        "Document Explorer",
        "Provenance, structure and extracted content for each source PDF. "
        "Raw PDFs stay out of Git; this page reads the committed manifest "
        "and processed corpus.",
    )

    manifest = load_manifest()
    choices = {d["document_id"]: d.get("official_title", d["document_id"])
               for d in manifest.get("documents", [])}
    if not choices:
        st.error("No manifest found. Run `python -m scripts.setup_data` first.")
        st.stop()

    doc_id = st.selectbox("Document", options=list(choices), format_func=lambda k: choices[k])
    spec = config.DOC_BY_ID[doc_id]
    doc = _manifest_doc(manifest, doc_id)

    _provenance(doc, spec)
    st.divider()
    _extraction(doc)
    st.divider()

    tab1, tab2, tab3 = st.tabs(["Structure", "Tables", "Chunks"])
    with tab1:
        _outline(doc_id)
    with tab2:
        _tables(doc_id)
    with tab3:
        _chunks(doc_id)


if __name__ == "__main__":
    main()

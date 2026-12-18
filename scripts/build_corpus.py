"""End-to-end corpus builder: download -> validate -> extract -> chunk."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Dict, List

from src import config
from src.ingestion.chunk_builder import (
    TokenCounter,
    build_baseline_chunks,
    build_structured_chunks,
    chunks_to_jsonl,
)
from src.ingestion.document_downloader import download_all
from src.ingestion.metadata_manager import build_manifest
from src.ingestion.pdf_extractor import blocks_to_dicts, extract_document_blocks
from src.ingestion.section_detector import build_outline
from src.ingestion.table_extractor import extract_document_tables
from src.ingestion.text_cleaner import clean_blocks

logger = logging.getLogger("policy_pal.build")


def _write_jsonl(path, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_corpus(download: bool = True, force_download: bool = False) -> Dict:
    t0 = time.time()
    if download:
        download_all(force=force_download)

    missing = [
        f"{spec.document_id}.pdf"
        for spec in config.DOCUMENTS
        if not (config.RAW_DIR / f"{spec.document_id}.pdf").exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Cannot rebuild the complete corpus; missing source PDFs in "
            f"{config.RAW_DIR}: {', '.join(missing)}. Copy the supplied PDFs "
            "there using their document_id filenames, or use the committed "
            "processed corpus without rebuilding."
        )

    counter = TokenCounter()
    logger.info("Token counter exact=%s", counter.is_exact)

    all_blocks: List[Dict] = []
    all_tables: List[Dict] = []
    all_chunks_struct: List[Dict] = []
    all_chunks_base: List[Dict] = []
    extra: Dict[str, Dict] = {}

    for spec in config.DOCUMENTS:
        path = config.RAW_DIR / f"{spec.document_id}.pdf"
        t_doc = time.time()
        doc_id = spec.document_id

        blocks = extract_document_blocks(doc_id, str(path))
        blocks = clean_blocks(blocks)
        tables = extract_document_tables(doc_id, str(path), blocks=blocks)
        outline = build_outline(blocks)

        base_chunks = build_baseline_chunks(doc_id, blocks, counter=counter)
        struct_chunks = build_structured_chunks(doc_id, blocks, tables, counter=counter)

        all_blocks.extend(blocks_to_dicts(blocks))
        all_tables.extend([t.to_dict() for t in tables])
        all_chunks_struct.extend([c.to_dict() for c in struct_chunks])
        all_chunks_base.extend([c.to_dict() for c in base_chunks])

        extra[doc_id] = {
            "blocks": len(blocks),
            "tables": len(tables),
            "sections": len(outline),
            "chunks_baseline": len(base_chunks),
            "chunks_structured": len(struct_chunks),
            "ocr_pages": [],
            "warnings": [w for t in tables for w in t.warnings],
        }
        logger.info(
            "%s: %d blocks, %d tables, %d baseline chunks, %d structured chunks (%.1fs)",
            doc_id,
            len(blocks),
            len(tables),
            len(base_chunks),
            len(struct_chunks),
            time.time() - t_doc,
        )

    _write_jsonl(config.BLOCKS_PATH, all_blocks)
    _write_jsonl(config.TABLES_PATH, all_tables)
    _write_jsonl(config.CHUNKS_PATH, all_chunks_struct)
    _write_jsonl(config.PROCESSED_DIR / "chunks_baseline.jsonl", all_chunks_base)

    # Table-of-contents outline for the Document Explorer
    outlines: Dict[str, List[Dict]] = {}
    for spec in config.DOCUMENTS:
        path = config.RAW_DIR / f"{spec.document_id}.pdf"
        if not path.exists():
            continue
        blocks = [
            b
            for b in all_blocks
            if b["document_id"] == spec.document_id
        ]
        from src.ingestion.pdf_extractor import Block

        objs = [Block(**b) for b in blocks]
        outlines[spec.document_id] = [
            {"title": s.title, "page_number": s.page_number, "level": s.level}
            for s in build_outline(objs)
        ]
    (config.PROCESSED_DIR / "outline.json").write_text(
        json.dumps(outlines, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    build_manifest(extra=extra)
    logger.info(
        "Corpus built in %.1fs: %d blocks, %d tables, %d chunks",
        time.time() - t0,
        len(all_blocks),
        len(all_tables),
        len(all_chunks_struct),
    )
    return extra


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    build_corpus(download="--no-download" not in sys.argv)

"""Validate the downloaded corpus and the processed artefacts.

Exit code 0 = healthy, 1 = problems found.  Used by ``python -m scripts.setup_data``
and by the test suite.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from src import config
from src.ingestion.document_downloader import sha256_of
from src.ingestion.pdf_validator import validate_pdf

problems: List[str] = []
notes: List[str] = []


def check(ok: bool, message: str) -> None:
    (notes if ok else problems).append(("PASS " if ok else "FAIL ") + message)


def main() -> int:
    problems.clear()
    notes.clear()
    # 1. raw PDFs -------------------------------------------------------
    for spec in config.DOCUMENTS:
        path = config.RAW_DIR / f"{spec.document_id}.pdf"
        check(path.exists(), f"{spec.document_id}: PDF downloaded")
        if not path.exists():
            continue
        rep = validate_pdf(path)
        check(rep.valid, f"{spec.document_id}: valid PDF ({rep.errors})")
        check(rep.page_count >= 1, f"{spec.document_id}: {rep.page_count} pages")
        check(
            rep.mean_chars_per_page > 400,
            f"{spec.document_id}: text density {rep.mean_chars_per_page:.0f} chars/page",
        )

    # 2. manifest -------------------------------------------------------
    if config.MANIFEST_PATH.exists():
        manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = {d["document_id"]: d for d in manifest["documents"]}
        check(
            set(entries) == {d.document_id for d in config.DOCUMENTS},
            "manifest covers exactly the configured searchable documents",
        )
        for doc_id, entry in entries.items():
            spec = config.DOC_BY_ID.get(doc_id)
            if spec is None:
                check(False, f"{doc_id}: manifest entry is not searchable")
                continue
            path = config.RAW_DIR / f"{doc_id}.pdf"
            if path.exists():
                actual = sha256_of(path)
                check(
                    actual == entry.get("sha256_checksum"),
                    f"{doc_id}: SHA-256 matches manifest",
                )
            if spec.direct_pdf_url:
                check(
                    entry.get("direct_pdf_url", "").lower().endswith(".pdf"),
                    f"{doc_id}: direct PDF URL recorded",
                )
            else:
                check(
                    entry.get("version_status") == "uploaded-local-unverified"
                    and not entry.get("direct_pdf_url"),
                    f"{doc_id}: local source provenance is disclosed",
                )
    else:
        check(False, "data/manifest.json exists")

    # 3. processed artefacts -------------------------------------------
    for path in (config.BLOCKS_PATH, config.TABLES_PATH, config.CHUNKS_PATH):
        check(path.exists(), f"{path.name} exists")
    if config.CHUNKS_PATH.exists():
        with config.CHUNKS_PATH.open(encoding="utf-8") as fh:
            chunks = [json.loads(l) for l in fh if l.strip()]
        by_doc = Counter(c["document_id"] for c in chunks)
        check(len(chunks) >= 1500, f"{len(chunks)} structured chunks")
        check(
            set(by_doc) == {d.document_id for d in config.DOCUMENTS},
            f"chunks cover exactly the configured documents ({len(by_doc)} found)",
        )
        tables = [c for c in chunks if c["content_type"] == "table"]
        check(len(tables) >= 100, f"{len(tables)} table chunks")
        check(
            all(c.get("page_number", 0) >= 1 for c in chunks),
            "every chunk carries a physical page number",
        )
        ids = [c["chunk_id"] for c in chunks]
        check(len(ids) == len(set(ids)), "chunk ids are unique")
    if config.TABLES_PATH.exists():
        with config.TABLES_PATH.open(encoding="utf-8") as fh:
            tbl = [json.loads(l) for l in fh if l.strip()]
        docs_with_tables = {t["document_id"] for t in tbl}
        check(len(tbl) >= 20, f"{len(tbl)} logical tables extracted")
        check(
            len(docs_with_tables) >= 3,
            f"tables found in {sorted(docs_with_tables)}",
        )
    if config.INDEX_PATH.exists():
        import numpy as np

        data = np.load(config.INDEX_PATH, allow_pickle=False)
        matrix = data["matrix"]
        check(matrix.shape[1] == 384, f"dense index shape {matrix.shape}")
        check(
            abs(float(np.linalg.norm(matrix[0])) - 1.0) < 0.05,
            "embeddings are L2-normalised",
        )

    for line in notes:
        print(line)
    for line in problems:
        print(line)
    print(f"\n{len(notes)} passed, {len(problems)} failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

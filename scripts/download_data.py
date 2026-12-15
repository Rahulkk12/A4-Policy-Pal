"""Thin wrapper: download the five official PDFs into data/raw/."""

from __future__ import annotations

import logging
import sys

from src.ingestion.document_downloader import download_all

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    force = "--force" in sys.argv
    for res in download_all(force=force):
        print(
            f"{res.document_id:12s} {res.size_bytes:>9d} bytes  "
            f"sha256={res.sha256}  re-downloaded={res.downloaded}"
        )
        print(f"{'':12s} source: {res.resolved_pdf_url}")

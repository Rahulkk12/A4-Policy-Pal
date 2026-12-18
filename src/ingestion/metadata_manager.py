"""Builds and maintains ``data/manifest.json``.

The manifest is the authoritative record of *exactly* which official PDF
version the benchmark was built from: URLs, revision labels, download
timestamps, page counts, SHA-256 checksums and parsing warnings.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src import config
from src.ingestion.document_downloader import DownloadResult, sha256_of
from src.ingestion.pdf_validator import ValidationReport, validate_pdf

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_manifest(
    downloads: Optional[List[DownloadResult]] = None,
    extra: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """Create (or refresh) the document manifest.

    ``extra`` may carry per-document parsing statistics such as block counts,
    table counts and extraction warnings.
    """
    extra = extra or {}
    manifest_path = config.MANIFEST_PATH
    existing: Dict = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # pragma: no cover
            logger.warning("Existing manifest unreadable; rebuilding from scratch.")
    prev_by_id = {d.get("document_id"): d for d in existing.get("documents", [])}

    download_map = {d.document_id: d for d in (downloads or [])}

    documents = []
    for spec in config.DOCUMENTS:
        prev = prev_by_id.get(spec.document_id, {})
        dl = download_map.get(spec.document_id)
        path = config.RAW_DIR / f"{spec.document_id}.pdf"
        if not path.exists():
            logger.warning("Manifest: %s not downloaded yet", spec.document_id)
        report: Optional[ValidationReport] = validate_pdf(path) if path.exists() else None
        sha = prev.get("sha256")
        if dl is not None:
            sha = dl.sha256
        elif path.exists() and not sha:
            sha = sha256_of(path)

        parsed = extra.get(spec.document_id, {})
        entry = {
            "document_id": spec.document_id,
            "official_title": spec.title,
            "publisher": spec.publisher,
            "official_landing_page": spec.landing_page,
            "direct_pdf_url": dl.resolved_pdf_url if dl else spec.direct_pdf_url,
            "original_publication_date": spec.publication_date,
            "latest_revision_date": spec.version_label,
            "version_status": (
                "frozen"
                if prev.get("version_status") == "frozen"
                else (
                    "uploaded-local-unverified"
                    if not spec.direct_pdf_url
                    else "current-at-download"
                )
            ),
            "download_timestamp": (
                prev.get("download_timestamp")
                if dl is None or not dl.downloaded
                else _now()
            ) or _now(),
            "pdf_page_count": report.page_count if report else prev.get("pdf_page_count"),
            "sha256_checksum": sha,
            "local_filename": path.name if path.exists() else None,
            "size_bytes": path.stat().st_size if path.exists() else prev.get("size_bytes"),
            "parsing_warnings": (report.warnings if report else []) + list(
                parsed.get("warnings", [])
            ),
            "extraction": {
                k: parsed.get(k)
                for k in ("blocks", "tables", "chunks_baseline", "chunks_structured", "ocr_pages")
                if k in parsed
            },
            "description": spec.description,
            "snapshot_date": prev.get("snapshot_date") or _now()[:10],
        }
        documents.append(entry)

    manifest = {
        "manifest_version": 1,
        "generated_at": _now(),
        "snapshot_date": (existing.get("snapshot_date") or _now()[:10]),
        "notes": (
            "Documents with configured source URLs were downloaded from those "
            "sources. Additional PDFs were supplied locally; their source URLs "
            "and current-version status have not been independently verified. "
            "Raw PDFs are excluded from Git; only this manifest and the "
            "processed corpus are committed."
        ),
        "documents": documents,
    }
    # Keep the manifest byte-stable when nothing actually changed: re-running
    # setup_data must not churn generated_at and dirty the git tree for no
    # reason (the timestamp records when the content last *changed*).
    if existing:
        prev_core = {k: v for k, v in existing.items() if k != "generated_at"}
        new_core = {k: v for k, v in manifest.items() if k != "generated_at"}
        if prev_core == new_core:
            manifest["generated_at"] = existing.get(
                "generated_at", manifest["generated_at"]
            )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Wrote %s", manifest_path)
    return manifest


def load_manifest() -> Dict:
    if not config.MANIFEST_PATH.exists():
        return build_manifest()
    return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))


def freeze_versions() -> None:
    """Mark the current manifest as the frozen benchmark snapshot."""
    manifest = load_manifest()
    for d in manifest["documents"]:
        d["version_status"] = "frozen"
    config.MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

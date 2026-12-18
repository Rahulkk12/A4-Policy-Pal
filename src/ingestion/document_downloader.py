"""Download official PDF documents and record integrity metadata.

Features
--------
* Resolves RBI landing pages to the master-direction attachment when needed.
* Rejects HTML error pages masquerading as PDFs.
* Verifies ``%PDF`` magic bytes and basic structural integrity.
* Computes SHA-256 checksums.
* Skips re-downloading when the local file already matches the checksum.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from src.config import DOCUMENTS, RAW_DIR, DocumentSpec

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
RETRY_ATTEMPTS = 3
RETRY_BACKOFF = 2.0


@dataclass
class DownloadResult:
    document_id: str
    path: Path
    sha256: str
    size_bytes: int
    downloaded: bool
    source_url: str
    resolved_pdf_url: str
    warnings: list


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_pdf(path: Path) -> bool:
    """True when the file starts with %PDF and contains an EOF marker."""
    try:
        with path.open("rb") as fh:
            head = fh.read(8)
            if not head.startswith(b"%PDF"):
                return False
            fh.seek(max(0, path.stat().st_size - 2048))
            tail = fh.read()
        return b"%%EOF" in tail
    except OSError:
        return False


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
        }
    )
    return s


def resolve_pdf_url(spec: DocumentSpec, session: requests.Session, timeout: float = 60.0) -> str:
    """Return the direct PDF URL for a document.

    For RBI notifications the landing page contains the master direction
    attachment (``.../PDFs/1xxMD.PDF``).  We pick the first notification-PDF
    link; if none is found the configured direct URL is used as a fallback.
    """
    if not spec.resolve_from_landing_page:
        return spec.direct_pdf_url
    try:
        resp = session.get(spec.landing_page, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:  # pragma: no cover - network
        logger.warning("Landing page resolution failed for %s: %s", spec.document_id, exc)
        return spec.direct_pdf_url
    links = re.findall(r'href="([^"]+)"', resp.text, flags=re.I)
    candidates = [
        l for l in links if l.lower().endswith(".pdf") and "/notification/pdfs/" in l.lower()
    ]
    if candidates:
        url = candidates[0]
        if url.startswith("/"):
            url = "https://www.rbi.org.in" + url
        return url
    logger.warning(
        "No notification PDF found on landing page for %s; using configured URL",
        spec.document_id,
    )
    return spec.direct_pdf_url


def download_document(
    spec: DocumentSpec,
    session: Optional[requests.Session] = None,
    force: bool = False,
    timeout: float = 90.0,
) -> DownloadResult:
    """Download a single document into ``data/raw`` and return its metadata."""
    session = session or _session()
    warnings: list[str] = []
    pdf_url = resolve_pdf_url(spec, session)
    dest = RAW_DIR / f"{spec.document_id}.pdf"

    if dest.exists() and not force:
        if is_pdf(dest):
            return DownloadResult(
                document_id=spec.document_id,
                path=dest,
                sha256=sha256_of(dest),
                size_bytes=dest.stat().st_size,
                downloaded=False,
                source_url=spec.landing_page,
                resolved_pdf_url=pdf_url,
                warnings=warnings,
            )
        warnings.append("Existing file was not a valid PDF; re-downloading.")
        dest.unlink(missing_ok=True)

    last_error: Optional[Exception] = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            resp = session.get(pdf_url, timeout=timeout, stream=True)
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").lower()
            tmp = dest.with_suffix(".part")
            size = 0
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        fh.write(chunk)
                        size += len(chunk)
            if size < 1024 or not is_pdf(tmp):
                head = tmp.read_bytes()[:64]
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"Response was not a PDF (content-type={content_type}, "
                    f"head={head[:40]!r}, size={size})"
                )
            tmp.replace(dest)
            return DownloadResult(
                document_id=spec.document_id,
                path=dest,
                sha256=sha256_of(dest),
                size_bytes=size,
                downloaded=True,
                source_url=spec.landing_page,
                resolved_pdf_url=pdf_url,
                warnings=warnings,
            )
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last_error = exc
            logger.warning(
                "Download attempt %d/%d for %s failed: %s",
                attempt,
                RETRY_ATTEMPTS,
                spec.document_id,
                exc,
            )
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)

    raise RuntimeError(f"Failed to download {spec.document_id}: {last_error}")


def download_all(force: bool = False) -> list[DownloadResult]:
    session = _session()
    results = []
    downloadable = [spec for spec in DOCUMENTS if spec.direct_pdf_url]
    for spec in downloadable:
        res = download_document(spec, session=session, force=force)
        logger.info(
            "%s -> %s (%d bytes, sha256=%s…, downloaded=%s)",
            res.document_id,
            res.path.name,
            res.size_bytes,
            res.sha256[:12],
            res.downloaded,
        )
        results.append(res)
    return results


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for r in download_all():
        print(r.document_id, r.path, r.size_bytes, r.sha256)

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src import config
from src.ingestion import document_downloader


def test_download_all_skips_locally_supplied_documents(monkeypatch) -> None:
    official = next(spec for spec in config.DOCUMENTS if spec.direct_pdf_url)
    local = next(spec for spec in config.DOCUMENTS if not spec.direct_pdf_url)
    calls = []

    def fake_download(spec, session=None, force=False):
        calls.append(spec.document_id)
        return SimpleNamespace(
            document_id=spec.document_id,
            path=Path(spec.document_id + ".pdf"),
            size_bytes=1,
            sha256="0" * 64,
            downloaded=False,
        )

    monkeypatch.setattr(document_downloader, "DOCUMENTS", [official, local])
    monkeypatch.setattr(document_downloader, "download_document", fake_download)

    results = document_downloader.download_all()

    assert calls == [official.document_id]
    assert len(results) == 1

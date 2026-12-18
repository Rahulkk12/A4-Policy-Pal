"""Re-running the manifest builder must be byte-stable.

``scripts/setup_data`` calls ``build_manifest`` every run; it used to stamp a
fresh ``generated_at`` even when nothing changed, so a routine setup re-run
dirtied the git tree.  The timestamp must survive an unchanged rebuild and
must still refresh when the content actually changes.
"""

from __future__ import annotations

import json

from src import config
from src.ingestion.metadata_manager import build_manifest

OLD = "2000-01-01T00:00:00Z"


def _build(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    # No raw PDFs in the temp dir -> no validation/downloads, but the entry
    # structure (and therefore its stability) is identical.
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    return build_manifest()


def _rewrite_generated_at(path, value):
    data = json.loads(path.read_text(encoding="utf-8"))
    data["generated_at"] = value
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_unchanged_content_preserves_generated_at(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    manifest_path = tmp_path / "manifest.json"
    _rewrite_generated_at(manifest_path, OLD)

    rebuilt = _build(tmp_path, monkeypatch)
    assert rebuilt["generated_at"] == OLD, (
        "an unchanged rebuild must keep the previous generated_at"
    )
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk["generated_at"] == OLD


def test_changed_content_refreshes_generated_at(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    manifest_path = tmp_path / "manifest.json"
    _rewrite_generated_at(manifest_path, OLD)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["documents"][0]["extraction"] = {"blocks": 123}
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    rebuilt = _build(tmp_path, monkeypatch)
    assert rebuilt["generated_at"] != OLD, (
        "content changes must be recorded with a fresh generated_at"
    )


def test_local_documents_are_not_claimed_as_current_downloads(tmp_path, monkeypatch):
    manifest = _build(tmp_path, monkeypatch)
    local_document = next(
        document
        for document in manifest["documents"]
        if not config.DOC_BY_ID[document["document_id"]].direct_pdf_url
    )
    assert local_document["version_status"] == "uploaded-local-unverified"

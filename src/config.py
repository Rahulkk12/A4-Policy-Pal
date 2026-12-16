"""Central configuration for Policy Pal.

All paths, model names and tunable parameters live here so that the
application, the ingestion pipeline and the evaluation scripts share a
single source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ARTIFACTS_DIR / "results"

MANIFEST_PATH = DATA_DIR / "manifest.json"
GOLD_PATH = DATA_DIR / "gold_questions.jsonl"
DEV_PATH = DATA_DIR / "dev_questions.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
BLOCKS_PATH = PROCESSED_DIR / "blocks.jsonl"
TABLES_PATH = PROCESSED_DIR / "tables.jsonl"
INDEX_PATH = PROCESSED_DIR / "index.npz"
ANNOTATIONS_PATH = RESULTS_DIR / "annotations.jsonl"

for _p in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, ARTIFACTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Local .env support (optional, stdlib only — no python-dotenv dependency)
# --------------------------------------------------------------------------
def _load_dotenv(path: Path) -> None:
    """Read ``KEY=VALUE`` lines from a local ``.env`` into ``os.environ``.

    Rules, chosen so behaviour is predictable and safe:

    * an environment variable already set in the shell **always wins** —
      the file never overrides it;
    * keys with an empty value are skipped, so a placeholder line like
      ``GEMINI_API_KEY=`` cannot mask a key configured elsewhere;
    * the file is gitignored (see ``.gitignore``) and is never logged.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")


# --------------------------------------------------------------------------
# Models / retrieval parameters
# --------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384
MAX_SEQ_LENGTH = 256  # all-MiniLM-L6-v2 default

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60

BASELINE_CHUNK_SIZE = 200  # model tokens
BASELINE_CHUNK_OVERLAP = 35
STRUCTURED_CHUNK_TARGET = 210  # model tokens
STRUCTURED_CHUNK_MAX = 240
STRUCTURED_CHUNK_OVERLAP = 30
TABLE_ROWS_PER_GROUP = 8

TOP_K = 24  # candidates kept per retriever before RRF
EVIDENCE_TOP_K = 12  # chunks handed to the generator

# Definitions-section fusion boost.  Chunks whose section heading contains
# "Definition(s)" get this multiplier on their RRF contribution in hybrid
# mode.  Regulatory documents keep their canonical definitions there, and a
# definitions-style answer (e.g. the OVD definition that answers "what
# documents ... for an individual") otherwise ranks ~43rd of 240 in both
# retrievers - outside the evidence window.  Tuned on the development set
# ONLY by scripts/tune_definitional_boost; 1.0 disables the boost.  The
# bm25/dense baseline variants never fuse, so they are unaffected.
# Outcome 2026-12-16: measured 1.0/1.5/2.0/3.0 after the page-furniture
# re-ingest - no candidate answered the reproduced failure question
# (purpose condition) and dev MRR degraded, so the shipped value is 1.0
# (boost disabled); the recall gap it was meant to close is disclosed in
# README/model card instead of being papered over with a net-harmful knob.
DEFINITIONAL_SECTION_BOOST = 1.0

# Evidence gate defaults.
# These were tuned on the development set (data/dev_questions.jsonl) by
# measuring correct-refusal vs false-refusal trade-offs; they are NOT fitted
# on the gold test set.
EVIDENCE_GATE = {
    "min_dense_cosine": 0.30,       # reported as a diagnostic
    "strong_dense_cosine": 0.45,    # a match this strong is sufficient alone
    "min_bm25_hits": 1,
    "min_coverage": 0.35,           # share of question content tokens covered
    "min_matched_tokens": 2,        # (when the question has >= 2 content tokens)
    "min_idf_coverage": 0.72,       # IDF-weighted share of question terms in
                                    # the evidence; the rare, decisive words
                                    # dominate.  Re-tuned on the development
                                    # set after the retrieval/selector fixes
                                    # (coverage over the full evidence list):
                                    # answerable >= 0.734, unanswerable <=
                                    # 0.701, exceptions <= 0.386 -> clean gap,
                                    # mid-gap 0.717 -> 0.72
    "min_rrf": 0.020,
    "max_evidence_distance": 0.62,
}


# --------------------------------------------------------------------------
# LLM provider selection
# --------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # auto | gemini | ollama | extractive
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))


def read_streamlit_secrets() -> Dict[str, str]:
    """Best-effort read of .streamlit/secrets.toml (never logged)."""
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover
        return {}
    p = ROOT / ".streamlit" / "secrets.toml"
    if not p.exists():
        return {}
    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
        return {k: str(v) for k, v in data.items()}
    except Exception:  # pragma: no cover
        return {}


# --------------------------------------------------------------------------
# Document specification (official sources)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DocumentSpec:
    document_id: str
    title: str
    publisher: str
    landing_page: str
    direct_pdf_url: str
    description: str
    publication_date: str
    version_label: str
    # RBI landing pages require resolving the master-direction attachment
    resolve_from_landing_page: bool = False


DOCUMENTS: List[DocumentSpec] = [
    DocumentSpec(
        document_id="rbi_kyc",
        title="Reserve Bank of India (Commercial Banks - Know Your Customer) Directions, 2025",
        publisher="Reserve Bank of India",
        landing_page="https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13141",
        direct_pdf_url="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/169MD.PDF",
        description=(
            "Customer acceptance policy, customer identification, due diligence, "
            "beneficial ownership, risk management, record keeping and reporting."
        ),
        publication_date="2025-11-27",
        version_label="Updated as on November 27, 2026",
        resolve_from_landing_page=True,
    ),
    DocumentSpec(
        document_id="rbi_rbc",
        title="Reserve Bank of India (Commercial Banks - Responsible Business Conduct) Directions, 2025",
        publisher="Reserve Bank of India",
        landing_page="https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13140",
        direct_pdf_url="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/170MD.PDF",
        description=(
            "Institutional framework, branch customer service, financial inclusion, "
            "payments and remittances, deposits and responsible lending conduct."
        ),
        publication_date="2025-10-01",
        version_label="Updated as on October 1, 2026",
        resolve_from_landing_page=True,
    ),
    DocumentSpec(
        document_id="rbi_cards",
        title="Reserve Bank of India (Commercial Banks - Credit Cards and Debit Cards: Issuance and Conduct) Directions, 2025",
        publisher="Reserve Bank of India",
        landing_page="https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13155",
        direct_pdf_url="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/155MD.PDF",
        description=(
            "Credit and debit card issuance, co-branding, customer protection, "
            "billing, limits and conduct requirements."
        ),
        publication_date="2025-10-01",
        version_label="Updated as on October 1, 2026",
        resolve_from_landing_page=True,
    ),
    DocumentSpec(
        document_id="sebi_ia",
        title="Master Circular for Investment Advisers",
        publisher="Securities and Exchange Board of India",
        landing_page=(
            "https://www.sebi.gov.in/legal/master-circulars/feb-2026/"
            "master-circular-for-investment-advisers_99569.html"
        ),
        direct_pdf_url="https://www.sebi.gov.in/sebi_data/attachdocs/feb-2026/1770375291405.pdf",
        description=(
            "Investment adviser registration, obligations, compliance, investor "
            "protection and client-related responsibilities."
        ),
        publication_date="2026-02-06",
        version_label="Issued February 6, 2026",
    ),
    DocumentSpec(
        document_id="sebi_lodr",
        title=(
            "Master Circular for compliance with the provisions of the Securities and "
            "Exchange Board of India (Listing Obligations and Disclosure Requirements) "
            "Regulations, 2015 by listed entities"
        ),
        publisher="Securities and Exchange Board of India",
        landing_page=(
            "https://www.sebi.gov.in/legal/master-circulars/jan-2026/"
            "master-circular-for-compliance-with-the-provisions-of-the-securities-and-"
            "exchange-board-of-india-listing-obligations-and-disclosure-requirements-"
            "regulations-2015-by-listed-entities_99432.html"
        ),
        direct_pdf_url="https://www.sebi.gov.in/sebi_data/attachdocs/jan-2026/1769776024792.pdf",
        description=(
            "Listing obligations, corporate disclosures, governance and regulatory "
            "reporting requirements for listed entities."
        ),
        publication_date="2026-01-30",
        version_label="Issued January 30, 2026",
    ),
]

DOC_BY_ID: Dict[str, DocumentSpec] = {d.document_id: d for d in DOCUMENTS}

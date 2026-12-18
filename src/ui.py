"""Shared Streamlit helpers used by ``app.py`` and every page.

Kept out of the pages themselves so the four screens render answers,
citations and diagnostics identically.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st

from src import config
from src.pipeline import Pipeline, get_pipeline

STATUS_LABEL = {
    "answered": "✅ Answered from the document",
    "not_found": "⛔ Refused – not found in this document",
    "refusal": "⛔ Refused",
}

VARIANT_LABELS = {
    "hybrid": "Hybrid RRF (final system)",
    "bm25": "BM25 only (baseline)",
    "dense": "Dense only (baseline)",
}


# --------------------------------------------------------------------------
# Cached data access
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading corpus, indexes and embedding model …")
def cached_pipeline(variant: str) -> Pipeline:
    return get_pipeline(variant)


@st.cache_data
def load_manifest() -> Dict:
    import json

    path = config.MANIFEST_PATH
    if not path.exists():
        return {"documents": []}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_outline() -> Dict:
    import json

    path = config.PROCESSED_DIR / "outline.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_tables() -> List[Dict]:
    import json

    path = config.TABLES_PATH
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@st.cache_data
def load_results_summary() -> Optional[Dict]:
    import json

    path = config.RESULTS_DIR / "gold_questions_summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_holdout_summary() -> Optional[Dict]:
    """Held-out summary, if it has been generated (report-only set)."""
    import json

    path = config.RESULTS_DIR.parent / "results_holdout" / "holdout_questions_summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_result_rows(variant: str) -> List[Dict]:
    import json

    path = config.RESULTS_DIR / f"gold_questions_{variant}.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def document_choices() -> Dict[str, str]:
    """``{document_id: short label}`` for the selector widgets."""
    out: Dict[str, str] = {config.ALL_DOCUMENTS: "All documents"}
    for spec in config.DOCUMENTS:
        short = spec.title
        for prefix in ("Reserve Bank of India (Commercial Banks - ", "SEBI "):
            if short.startswith(prefix):
                short = short[len(prefix):]
        out[spec.document_id] = f"{short} — {spec.publisher}"
    return out


# --------------------------------------------------------------------------
# Theme — Hostinger "Hawthorne" financial template
#
# Near-black green-tinted background, lime accent (#c6f432), white extra-bold
# headings, pill buttons, a lime stats band.  The base palette lives in
# ``.streamlit/config.toml``; this block styles the individual components.
# Injected by ``inject_theme()``, which every screen calls.
# --------------------------------------------------------------------------
THEME_CSS = """
<style>
:root {
  --pp-bg: #0a120d;
  --pp-surface: #101a13;
  --pp-surface-2: #0e1812;
  --pp-border: #1e2b22;
  --pp-field: #24352a;
  --pp-lime: #c6f432;
  --pp-lime-soft: rgba(198, 244, 50, 0.12);
  --pp-text: #f2f5f2;
  --pp-muted: #8fa197;
}

/* ---- page chrome ------------------------------------------------------- */
[data-testid="stAppViewContainer"] { background: var(--pp-bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { background: transparent; }
.main .block-container { padding-top: 1.6rem; max-width: 1200px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--pp-field); border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::selection { background: rgba(198, 244, 50, 0.28); }

/* ---- typography -------------------------------------------------------- */
h1, h2, h3, h4, h5 {
  color: #ffffff !important;
  font-weight: 800 !important;
  letter-spacing: -0.015em;
}
h1 { font-size: 2.55rem; line-height: 1.12; }
h2 { font-size: 1.65rem; }
h3 { font-size: 1.28rem; }
h4 { font-size: 1.05rem; }
[data-testid="stMarkdownContainer"] p { line-height: 1.65; }
strong { color: #ffffff; }
[data-testid="stCaptionContainer"],
[data-testid="stCaption"] p,
p[data-testid="stCaption"] {
  color: var(--pp-muted);
  font-size: 0.86rem;
}
a,
[data-testid="stMarkdownContainer"] a,
[data-testid="stCaptionContainer"] a,
[data-testid="stSidebar"] a {
  color: var(--pp-lime) !important;
}
a:hover,
[data-testid="stMarkdownContainer"] a:hover,
[data-testid="stSidebar"] a:hover {
  color: #d9ff66 !important;
}
blockquote {
  border-left: 3px solid var(--pp-lime);
  background: var(--pp-lime-soft);
  padding: 8px 14px;
  border-radius: 0 8px 8px 0;
  color: #dfe7e2;
}
code {
  background: var(--pp-surface-2);
  color: #d9f77e;
  border: 1px solid var(--pp-border);
  border-radius: 6px;
  padding: 1px 5px;
  font-size: 0.84em;
}
pre code { color: var(--pp-text); background: transparent; border: none; }
hr, [data-testid="stDivider"] > div { border-color: var(--pp-border); }

/* ---- sidebar ----------------------------------------------------------- */
[data-testid="stSidebar"] {
  background: #0b1510;
  border-right: 1px solid var(--pp-border);
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
  font-size: 0.78rem !important;
  text-transform: uppercase;
  letter-spacing: 0.16em;
  color: var(--pp-lime) !important;
  margin-bottom: 0.4rem;
}
[data-testid="stSidebar"] strong { color: #ffffff; }
[data-testid="stSidebarNav"] li { border-radius: 10px; }
[data-testid="stSidebarNav"] li:hover { background: var(--pp-lime-soft); }
[data-testid="stSidebarNav"] li[aria-current="page"],
[data-testid="stSidebarNav"] li[aria-selected="true"] {
  background: var(--pp-lime-soft);
}
[data-testid="stSidebarNav"] li[aria-current="page"] a,
[data-testid="stSidebarNav"] li[aria-selected="true"] a {
  color: var(--pp-lime) !important;
  font-weight: 700;
}

/* ---- widget labels ----------------------------------------------------- */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
  color: var(--pp-muted);
  font-weight: 600;
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

/* ---- inputs ------------------------------------------------------------ */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-baseweb="input"] input {
  background: var(--pp-surface-2) !important;
  border: 1px solid var(--pp-field) !important;
  border-radius: 10px !important;
  color: var(--pp-text) !important;
}
[data-testid="stTextArea"] textarea:focus,
[data-testid="stTextInput"] input:focus,
[data-baseweb="input"] input:focus {
  border-color: var(--pp-lime) !important;
  box-shadow: 0 0 0 2px rgba(198, 244, 50, 0.22) !important;
}
textarea::placeholder { color: #62756a !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--pp-surface-2) !important;
  border-color: var(--pp-field) !important;
  border-radius: 10px !important;
}
[data-testid="stSelectbox"] input { color: var(--pp-text) !important; }
[data-baseweb="menu"] {
  background: var(--pp-surface) !important;
  border: 1px solid var(--pp-border);
  border-radius: 10px;
}
[data-baseweb="menu"] [role="option"] { color: var(--pp-text); }
[data-baseweb="menu"] [role="option"]:hover,
[data-baseweb="menu"] [role="option"][aria-selected="true"] {
  background: var(--pp-lime-soft) !important;
}
[data-baseweb="tag"] {
  background: var(--pp-lime-soft) !important;
  color: var(--pp-lime) !important;
  border-radius: 999px !important;
}
[data-testid="stCheckbox"] span,
[data-testid="stRadio"] span { color: var(--pp-text); }

/* ---- buttons: pill ----------------------------------------------------- */
[data-testid="stButton"] button,
button[kind="secondary"],
button[kind="primary"] {
  border-radius: 999px !important;
  font-weight: 700 !important;
  letter-spacing: 0.03em;
  transition: all 0.15s ease;
  background: transparent !important;
  border: 1px solid var(--pp-field) !important;
  color: var(--pp-text) !important;
}
[data-testid="stButton"] button:hover {
  border-color: var(--pp-lime) !important;
  color: var(--pp-lime) !important;
  background: var(--pp-lime-soft) !important;
}
[data-testid="stButton"] button[kind="primary"],
[data-testid="baseButton-primary"],
button[kind="primary"] {
  background: var(--pp-lime) !important;
  border-color: var(--pp-lime) !important;
  color: #0a120d !important;
}
[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="baseButton-primary"]:hover,
button[kind="primary"]:hover {
  background: #d9ff66 !important;
  border-color: #d9ff66 !important;
  color: #0a120d !important;
}

/* ---- alerts ------------------------------------------------------------ */
[data-testid="stAlert"] { border-radius: 12px; border-width: 1px; }
[data-testid="stSuccess"] {
  background: rgba(198, 244, 50, 0.07);
  border-color: rgba(198, 244, 50, 0.4);
  color: #e9ffb8;
}
[data-testid="stError"] {
  background: rgba(239, 68, 68, 0.08);
  border-color: rgba(239, 68, 68, 0.4);
  color: #fecaca;
}
[data-testid="stInfo"] {
  background: rgba(96, 165, 250, 0.07);
  border-color: rgba(96, 165, 250, 0.35);
  color: #dbeafe;
}
[data-testid="stWarning"] {
  background: rgba(250, 204, 21, 0.07);
  border-color: rgba(250, 204, 21, 0.35);
  color: #fef3c7;
}

/* ---- containers, expanders, tabs -------------------------------------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--pp-surface);
  border-color: var(--pp-border) !important;
  border-radius: 12px;
}
[data-testid="stExpander"] details {
  background: var(--pp-surface);
  border: 1px solid var(--pp-border);
  border-radius: 12px;
}
[data-testid="stExpander"] summary { font-weight: 700; color: #ffffff; }
[role="tablist"] { border-bottom: 1px solid var(--pp-border); }
[role="tab"] { color: var(--pp-muted) !important; font-weight: 600; }
[role="tab"][aria-selected="true"],
[role="tab"][aria-selected="true"] span {
  color: var(--pp-lime) !important;
}

/* ---- metrics ----------------------------------------------------------- */
[data-testid="stMetric"] {
  background: var(--pp-surface);
  border: 1px solid var(--pp-border);
  border-radius: 12px;
  padding: 12px 16px;
}
[data-testid="stMetricLabel"] {
  color: var(--pp-muted);
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
[data-testid="stMetricValue"] { color: var(--pp-lime); font-weight: 800; }

/* ---- dataframes -------------------------------------------------------- */
[data-testid="stDataFrame"] { border: 1px solid var(--pp-border); border-radius: 10px; }

/* ---- hero (main screen) ------------------------------------------------ */
.pp-hero { padding: 18px 0 6px; }
.pp-eyebrow {
  color: var(--pp-lime);
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  margin-bottom: 14px;
}
.pp-hero-title {
  color: #ffffff;
  font-size: clamp(2.3rem, 4.6vw, 3.4rem);
  font-weight: 800;
  line-height: 1.05;
  letter-spacing: -0.03em;
  margin: 0 0 16px;
}
.pp-accent { color: var(--pp-lime); }
.pp-hero-sub {
  color: var(--pp-muted);
  font-size: 1.04rem;
  line-height: 1.65;
  max-width: 780px;
  margin-bottom: 26px;
}
.pp-hero-stats {
  display: flex;
  flex-wrap: wrap;
  background: var(--pp-lime);
  border-radius: 16px;
  padding: 16px 6px;
  margin-bottom: 10px;
}
.pp-stat {
  flex: 1 1 auto;
  min-width: 150px;
  text-align: center;
  background: transparent !important;
  border: none !important;
  padding: 6px 14px;
  border-right: 1px solid rgba(10, 18, 13, 0.18) !important;
}
.pp-stat:last-child { border-right: none !important; }
.pp-stat-num {
  display: block;
  color: #0a120d;
  font-size: 2rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.pp-stat-label {
  display: block;
  color: rgba(10, 18, 13, 0.72);
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  margin-top: 4px;
}
</style>
"""


def inject_theme() -> None:
    """Inject the Hawthorne component CSS exactly once per page run."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_answer(result, spec) -> None:
    """Render one ``AnswerResult``: status, answer, citations, evidence."""
    status = result.status
    label = STATUS_LABEL.get(status, status)
    if result.document_id == config.ALL_DOCUMENTS:
        label = ("✅ Answered from the documents" if status == "answered"
                 else "⛔ Insufficient evidence across the documents")
    if status == "answered":
        st.success(label)
    else:
        st.error(label)

    payload = result.payload or {}

    if status == "answered":
        st.markdown(payload.get("answer", ""))
        conditions = payload.get("important_conditions") or []
        if conditions:
            with st.expander("Important conditions", expanded=False):
                for c in conditions:
                    st.markdown(f"- {c}")
        if payload.get("extractive"):
            if getattr(result, "provider", "") == "rbi_kyc_clause_route":
                st.caption(
                    "Source-routed answer: the summary is grounded in the cited "
                    "RBI clauses, with the verified source text shown below."
                )
            elif getattr(result, "generation_status", "") == "fallback":
                st.caption(
                    "Source excerpts are shown because generation failed or "
                    "the generated claims could not all be matched to their citations."
                )
            else:
                st.caption(
                    "Extractive mode: every sentence above is quoted verbatim "
                    "from the retrieved passages. No language-model API key was "
                    "available, so nothing was paraphrased or invented."
                )
    else:
        st.info(payload.get("answer", "No answer available."))

    note = payload.get("uncertainty_note")
    if note and status != "answered":
        st.caption(note)

    _render_citations(result, spec, status)
    _render_evidence(result)
    _render_diagnostics(result)


def _render_citations(result, spec, status: str) -> None:
    citations = result.citations or []
    rejected = result.rejected_citations or []

    if status != "answered":
        return

    st.subheader("Citations")
    if not citations:
        st.warning("No citation could be verified for this answer.")
    uploaded_sources = {}
    for c in citations:
        source_spec = config.DOC_BY_ID.get(c.get("document_id")) or spec
        source_path = (config.RAW_DIR / f"{source_spec.document_id}.pdf"
                       if source_spec is not None else None)
        if source_path is not None and not source_path.exists() and source_spec.document_id not in uploaded_sources:
            uploaded_sources[source_spec.document_id] = st.file_uploader(
                f"Source PDF for {source_spec.title}", type=["pdf"],
                key=f"source_pdf_{source_spec.document_id}",
            )
        uploaded_source = uploaded_sources.get(source_spec.document_id) if source_spec else None
        page = c.get("page_number", "?")
        ctype = c.get("content_type", "text")
        icon = "▦" if ctype == "table" else "¶"
        header = (
            f"{icon} {c.get('document_title') or (spec.title if spec else '')} "
            f"— page {page}"
        )
        if c.get("section"):
            header += f" · {c['section']}"
        if c.get("table_id"):
            header += f" · {c['table_id']}"
        with st.container(border=True):
            st.markdown(f"**{header}**")
            st.markdown(f"> {c.get('quote', '')}")
            st.caption(
                f"source `{c.get('source_id')}` · chunk `{c.get('chunk_id')}` · "
                f"support {c.get('support_score', 0):.2f} · "
                f"version: {c.get('document_version', 'n/a')}"
            )
            if source_path is not None and (source_path.exists() or uploaded_source):
                button_key = (
                    f"prepare_highlight_{source_spec.document_id}_"
                    f"{c.get('source_id')}_{page}"
                )
                download_key = f"{button_key}_pdf"
                if st.button("Prepare highlighted source page", key=button_key):
                    import fitz

                    from src.utils.pdf_highlight import highlighted_page_pdf

                    source = (
                        uploaded_source.getvalue()
                        if uploaded_source is not None
                        else source_path
                    )
                    try:
                        st.session_state[download_key] = highlighted_page_pdf(
                            source, int(page), c.get("quote", "")
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        if isinstance(exc, fitz.FileDataError):
                            st.warning(f"Could not read the source PDF: {exc}")
                        else:
                            st.warning(f"Could not highlight this citation: {exc}")
                highlighted_pdf = st.session_state.get(download_key)
                if highlighted_pdf:
                    st.download_button(
                        "Download highlighted PDF page",
                        data=highlighted_pdf,
                        file_name=(
                            f"{source_spec.document_id}-page-{page}-highlighted.pdf"
                        ),
                        mime="application/pdf",
                        key=f"{download_key}_download",
                    )
    if rejected:
        with st.expander(f"{len(rejected)} citation(s) rejected by the verifier"):
            for r in rejected:
                st.markdown(
                    f"- `{r.get('source_id')}` — **{r.get('reason')}**: "
                    f"{r.get('quote', '')[:160]}"
                )


def _render_evidence(result) -> None:
    evidence = result.evidence or []
    if not evidence:
        return
    with st.expander(f"Retrieved evidence ({len(evidence)} passages)", expanded=False):
        for ev in evidence:
            chunk = ev.chunk
            dense = ev.dense_score
            bm25 = ev.bm25_score
            meta = (
                f"page {chunk.get('page_number')} · {chunk.get('content_type')} · "
                f"RRF {ev.rrf_score:.4f}"
            )
            if dense is not None:
                meta += f" · dense {dense:.3f}"
            if bm25 is not None:
                meta += f" · BM25 {bm25:.2f}"
            st.markdown(f"**`{ev.source_id}`** {chunk.get('chunk_id')} — {meta}")
            text = " ".join(chunk.get("text", "").split())
            st.caption(text[:600] + (" …" if len(text) > 600 else ""))


def _render_diagnostics(result) -> None:
    d = result.diagnostics or {}
    if not d:
        return
    gate = result.gate or {}
    with st.expander("Evidence gate diagnostics", expanded=False):
        cols = st.columns(4)
        cols[0].metric("IDF coverage", f"{d.get('idf_coverage', 0):.3f}")
        cols[1].metric("Token coverage", f"{d.get('coverage', 0):.3f}")
        cols[2].metric("Best dense cosine", f"{d.get('max_dense', 0):.3f}")
        cols[3].metric("Best RRF score", f"{d.get('max_rrf', 0):.5f}")
        st.caption(
            f"gate: **{gate.get('reason', 'n/a')}** · mode `{d.get('mode')}` · "
            f"{d.get('candidates', 0)} candidates · "
            f"matched {d.get('matched_tokens', 0)}/{d.get('content_tokens', 0)} "
            f"question terms · failed checks: "
            f"{', '.join(d.get('failed_checks', [])) or 'none'}"
        )
        st.caption(
            "Thresholds live in `src/config.py::EVIDENCE_GATE` and were tuned "
            "on the development set only (`data/dev_questions.jsonl`)."
        )
        if result.warnings:
            for w in result.warnings:
                st.warning(w)
        st.caption(
            f"latency {result.latency_s:.2f}s · generation `{result.mode}` · "
            f"provider `{result.provider}`"
        )


def page_header(title: str, subtitle: str = "") -> None:
    inject_theme()
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def hero(
    stats: List[tuple],
    eyebrow: str = "Nexora AI Lab · Round 1",
    title: str = "",
    subtitle: str = "",
) -> None:
    """Hawthorne-style landing hero: eyebrow, oversized headline with a lime
    accent, subtitle, and a solid-lime stats band.

    ``stats`` is a list of ``(value, label)`` pairs — callers pass real,
    computed values only (never placeholders).
    """
    inject_theme()
    parts = [
        '<div class="pp-hero">',
        f'<div class="pp-eyebrow">{eyebrow}</div>',
        f'<div class="pp-hero-title">{title}</div>',
    ]
    if subtitle:
        parts.append(f'<p class="pp-hero-sub">{subtitle}</p>')
    if stats:
        parts.append('<div class="pp-hero-stats">')
        for value, label in stats:
            parts.append(
                f'<div class="pp-stat"><span class="pp-stat-num">{value}</span>'
                f'<span class="pp-stat-label">{label}</span></div>'
            )
        parts.append("</div>")
    parts.append("</div>")
    st.markdown("\n".join(parts), unsafe_allow_html=True)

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
    out: Dict[str, str] = {}
    for spec in config.DOCUMENTS:
        short = spec.title
        for prefix in ("Reserve Bank of India (Commercial Banks - ", "SEBI "):
            if short.startswith(prefix):
                short = short[len(prefix):]
        out[spec.document_id] = f"{short} — {spec.publisher}"
    return out


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_answer(result, spec) -> None:
    """Render one ``AnswerResult``: status, answer, citations, evidence."""
    status = result.status
    label = STATUS_LABEL.get(status, status)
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
            if getattr(result, "generation_status", "") == "fallback":
                st.caption(
                    "Extractive mode: every sentence above is quoted verbatim "
                    "from the retrieved passages. The language-model request "
                    "failed or timed out, so the answer fell back to quoting "
                    "instead of paraphrasing — the exact error is reported "
                    "below."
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
    for c in citations:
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
    st.title(title)
    if subtitle:
        st.caption(subtitle)

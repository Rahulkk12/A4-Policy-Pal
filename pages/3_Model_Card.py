"""Model Card & Limitations — what the system is, how it measured, what failed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.evaluation.reporting import VARIANT_LABELS
from src.ui import load_holdout_summary, load_manifest, load_results_summary, page_header

st.set_page_config(page_title="Model Card & Limitations", page_icon="⚖️", layout="wide")


def _corpus_counts() -> dict:
    out = {"blocks": 0, "tables": 0, "structured": 0, "baseline": 0, "pages": 0}
    manifest = load_manifest()
    for d in manifest.get("documents", []):
        ex = d.get("extraction") or {}
        out["blocks"] += ex.get("blocks", 0)
        out["tables"] += ex.get("tables", 0)
        out["structured"] += ex.get("chunks_structured", 0)
        out["baseline"] += ex.get("chunks_baseline", 0)
        out["pages"] += d.get("pdf_page_count", 0)
    return out


def _metrics_block() -> None:
    summary = load_results_summary()
    st.subheader("Measured performance")
    if not summary:
        st.warning(
            "No results found — run `python -m src.evaluation.run_evaluation`. "
            "This page deliberately shows nothing rather than invented numbers."
        )
        return
    hy = summary.get("hybrid", {})
    bm = summary.get("bm25", {})
    dn = summary.get("dense", {})

    st.markdown(
        f"On the 44-question gold set, the final hybrid system reached "
        f"**Hit@5 {hy.get('hit5', 0):.3f}**, **overall accuracy "
        f"{hy.get('accuracy', 0):.3f}**, **correct refusal rate "
        f"{hy.get('correct_refusal_rate', 0):.3f}** and **false refusal rate "
        f"{hy.get('false_refusal_rate', 0):.3f}**, against "
        f"{VARIANT_LABELS['bm25']}: accuracy {bm.get('accuracy', 0):.3f} "
        f"(false refusal {bm.get('false_refusal_rate', 0):.3f}), and "
        f"{VARIANT_LABELS['dense']}: accuracy {dn.get('accuracy', 0):.3f} "
        f"(false refusal {dn.get('false_refusal_rate', 0):.3f})."
    )
    st.caption(
        "These figures are read from `artifacts/results/gold_questions_summary.json`; "
        "they are measurements, not estimates."
    )

    rows = [
        ("Hit@3", "hit3"), ("Hit@5", "hit5"), ("MRR", "mrr"),
        ("Overall accuracy", "accuracy"),
        ("Answerable accuracy", "answerable_accuracy"),
        ("Correct refusal rate", "correct_refusal_rate"),
        ("False refusal rate", "false_refusal_rate"),
        ("Citation accuracy", "citation_accuracy"),
        ("Citation coverage", "citation_coverage"),
    ]
    header = "| Metric | " + " | ".join(
        VARIANT_LABELS[v] for v in ("bm25", "dense", "hybrid") if v in summary
    ) + " |"
    sep = "|---" * 4 + "|"
    lines = [header, sep]
    for label, key in rows:
        cells = []
        for v in ("bm25", "dense", "hybrid"):
            val = summary.get(v, {}).get(key)
            cells.append(f"{val:.3f}" if isinstance(val, (int, float)) else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    st.markdown("\n".join(lines))

    hold = load_holdout_summary()
    if hold:
        h = hold.get("hybrid", {})
        st.markdown(
            f"**Held-out check (23 questions, evaluated after all fixes):** "
            f"hybrid accuracy **{h.get('accuracy', 0):.3f}**, answerable accuracy "
            f"**{h.get('answerable_accuracy', 0):.3f}**, false refusal rate "
            f"**{h.get('false_refusal_rate', 0):.3f}** — versus 0.478 / 0.294 / "
            f"0.235 before the fix round. The gold set above was used for "
            f"diagnosis, so its accuracy is in-sample; the held-out number is "
            f"the honest estimate."
        )
        st.caption(
            "Read from `artifacts/results_holdout/holdout_questions_summary.json`."
        )


def main() -> None:
    page_header(
        "Model Card & Limitations",
        "Intended use, method, measured results, and an honest account of "
        "what does not work.",
    )

    c = _corpus_counts()
    st.markdown(
        f"""
**What Policy Pal is.** A retrieval-augmented question-answering system over
18 indexed Indian legal and regulatory PDFs ({c['pages']:,} pages,
{c['blocks']:,} text blocks, {c['tables']} extracted tables,
{c['structured']:,} structure-aware chunks). It answers only from the
document the user selects, cites the page it took each sentence from, and
refuses when the document does not contain the answer.

The five RBI/SEBI sources in the benchmark were downloaded from official
URLs. Thirteen additional PDFs were supplied locally; their source URLs and
current-version status have not been independently verified. The reported
evaluation covers only the original five benchmark documents.

**Intended use.** Exploring and cross-checking published regulation. Not
legal, investment or compliance advice; the citations are the deliverable,
not the prose.
"""
    )

    st.divider()
    st.markdown("### Method")
    st.markdown(
        """
- **Ingestion** — PyMuPDF page text plus `find_tables`, with continuation
  rows merged across page breaks, headers/footers stripped, and a
  table-of-contents detector so TOC lines never become chunks.
- **Chunking** — the final system chunks by detected section and keeps table
  rows whole; both baselines use fixed-size 200-token chunks with overlap.
- **Retrieval** — per-document BM25 (rank-bm25) and
  `sentence-transformers/all-MiniLM-L6-v2` cosine, fused with Reciprocal Rank
  Fusion (k=60). Per-document indexes make isolation structural.
- **Evidence gate** — a passage must clear lexical, semantic and
  IDF-weighted term-coverage thresholds before generation runs.
- **Generation** — with an LLM key, a fixed prompt and structured output;
  without one, an extractive path that quotes verbatim sentences and never
  paraphrases. Both go through the same citation verifier.
- **Citation verification** — the model only ever sees `S1…S8` labels; page
  numbers and titles are attached afterwards from chunk metadata, and a quote
  is accepted only if it occurs in the chunk the label points at.
"""
    )

    st.divider()
    _metrics_block()

    st.divider()
    st.markdown("### What failed / known limitations")
    st.markdown(
        """
1. **Held-out accuracy is 0.739, not the gold set's in-sample 1.000.** The
   gold set was used to diagnose fixes during development. Of the six held-out
   failures, two are gate refusals where retrieval already found the answer
   (the threshold cannot be lowered without losing unanswerable refusals on
   dev) and four are table questions answered with a header row instead of the
   specific cell. They were left unfixed on purpose — iterating on them would
   turn the holdout into a second dev set.
2. **Refusal is imperfect in both directions.** The hybrid system still
   answers some questions the document does not contain (e.g. a GST rate
   question passes the gate because several of its terms are genuinely rare
   in that document), and it refuses some answerable questions whose wording
   differs enough from the document to drop IDF coverage below threshold
   (held-out false-refusal rate 0.118).
3. **Table questions remain the hard case.** The table-aware system is far
   better than both baselines here, but scenario-style tables (multi-column
   illustrations) are still frequently answered with the table's header or
   lead-in paragraph instead of the specific cell.
4. **Citation accuracy is the strictest metric we report.** It scores each
   emitted citation against the gold page set, so a correct answer that also
   quotes a neighbouring page is partially penalised. `citation coverage`
   (at least one correct citation) is the more forgiving companion number.
5. **Dense-only is over-cautious.** The evidence gate includes an
   IDF-weighted lexical check, which is required for verifiable citations but
   structurally disadvantages a purely semantic retriever — that is why the
   dense baseline shows a much higher false-refusal rate.
6. **Extractive answers are not fluent summaries.** With no LLM key
   configured the answer is a short list of verbatim sentences. That is a
   deliberate trade: no hallucination, less readability.
7. **16% of chunks exceed the dense encoder's window.** 328 of 2,039 chunks
   are longer than all-MiniLM-L6-v2's 256-token limit (worst: 966 tokens), so
   their dense vectors cover only the opening of the chunk — `setup_data`
   prints a truncation warning for exactly this. BM25 indexes the full text
   and RRF combines both retrievers, but the dense signal for those chunks is
   partial. Re-chunking after seeing held-out results would invalidate the
   frozen evaluation, so the system was left as measured.
8. **No deployment claim, limited adversarial coverage.** The app was run
   locally; no cloud deployment and no human expert review. Adversarial
   testing is the 12-question challenge set (`data/adversarial_questions.jsonl`,
   report-only): hybrid refuses all four cross-document lures and fails three
   answerables — the reproduced recall gap, one incomplete extractive answer,
   and one gate false refusal on a comparison question (root causes in the
   README's adversarial section). None were tuned away.
9. **Single-session history.** All commits were made in one working
   session, so the Git dates do not span the three days the challenge
   describes. Nothing was backdated.
"""
    )

    st.divider()
    st.markdown("### Reproduce")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python -m scripts.setup_data\n"
        "streamlit run app.py",
        language="bash",
    )
    st.markdown(
        "Regenerate the numbers on this page with "
        "`python -m src.evaluation.run_evaluation`, and run the tests with "
        "`python -m pytest tests -q`."
    )


if __name__ == "__main__":
    main()

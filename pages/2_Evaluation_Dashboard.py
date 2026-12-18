"""Evaluation Dashboard: the measured comparison of the three systems.

Every number on this page comes from ``artifacts/results/`` produced by
``python -m src.evaluation.run_evaluation``.  Nothing here is hand-written.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config
from src.evaluation.reporting import VARIANT_LABELS
from src.ui import load_result_rows, load_results_summary, page_header

st.set_page_config(page_title="Evaluation Dashboard", page_icon="📊", layout="wide")

ORDER = ["bm25", "dense", "hybrid"]
COLORS = {"bm25": "#94a3b8", "dense": "#60a5fa", "hybrid": "#c6f432"}

METRIC_ROWS = [
    ("Hit@3", "hit3"),
    ("Hit@5", "hit5"),
    ("MRR", "mrr"),
    ("Overall accuracy", "accuracy"),
    ("Answerable accuracy", "answerable_accuracy"),
    ("Correct refusal rate", "correct_refusal_rate"),
    ("False refusal rate", "false_refusal_rate"),
    ("Citation accuracy", "citation_accuracy"),
    ("Citation coverage", "citation_coverage"),
]
TYPES = ["text", "table", "unanswerable", "exception"]


def _dark(fig):
    """Transparent plot background with light text — Hawthorne dark theme."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f2f5f2"),
        title_font_color="#f2f5f2",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#1e2b22", zerolinecolor="#1e2b22"),
        yaxis=dict(gridcolor="#1e2b22", zerolinecolor="#1e2b22"),
    )
    return fig


def _missing() -> None:
    st.warning(
        "No evaluation results found.\n\n"
        "Run:\n\n```\npython -m src.evaluation.run_evaluation\n```\n\n"
        "This scores all three systems on `data/gold_questions.jsonl` and "
        "writes JSON/JSONL into `artifacts/results/`."
    )
    st.stop()


def _retrieval_comparison() -> None:
    """Show the separately recorded retrieval experiment alongside prior results."""
    st.subheader("Current hybrid retrieval")
    split = st.selectbox("Evaluation set", ["dev", "gold", "holdout", "adversarial"])
    root = config.ARTIFACTS_DIR
    current = root / f"results_retrieval_{split}" / f"{split}_questions_summary.json"
    previous = root / ("results" if split == "gold" else f"results_{split}") / f"{split}_questions_summary.json"
    if not current.exists() or not previous.exists():
        st.info("Run the retrieval evaluation to populate this comparison.")
        return
    with current.open(encoding="utf-8") as fh:
        after = json.load(fh)["hybrid"]
    with previous.open(encoding="utf-8") as fh:
        before = json.load(fh)["hybrid"]
    st.dataframe(pd.DataFrame([
        {"Metric": label, "Previous": round(before[key], 3), "Current": round(after[key], 3)}
        for label, key in METRIC_ROWS if key in before and key in after
    ]), hide_index=True, width="stretch")
    st.caption("Recorded extractive evaluations. Claim checks for generated answers are not measured by these runs.")


def _overall_chart(summaries: dict) -> None:
    rows = []
    for v in ORDER:
        if v not in summaries:
            continue
        for label, key in METRIC_ROWS:
            val = summaries[v].get(key)
            if isinstance(val, (int, float)):
                rows.append(
                    {"System": VARIANT_LABELS[v], "Metric": label, "Value": val}
                )
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Metric",
        y="Value",
        color="System",
        color_discrete_map={VARIANT_LABELS[k]: COLORS[k] for k in COLORS},
        barmode="group",
        range_y=[0, 1],
        title="Overall metrics",
    )
    fig.update_layout(height=460, legend_title_text="")
    st.plotly_chart(_dark(fig), width="stretch")
    st.caption(
        "Higher is better except the false-refusal rate, which is "
        "lower-is-better."
    )


def _by_type_chart(summaries: dict) -> None:
    rows = []
    for v in ORDER:
        s = summaries.get(v)
        if not s:
            continue
        for t in TYPES:
            bt = s.get("by_type", {}).get(t)
            if bt:
                rows.append(
                    {
                        "System": VARIANT_LABELS[v],
                        "Question type": t,
                        "Accuracy": bt["accuracy"],
                        "n": bt["count"],
                    }
                )
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Question type",
        y="Accuracy",
        color="System",
        color_discrete_map={VARIANT_LABELS[k]: COLORS[k] for k in COLORS},
        barmode="group",
        range_y=[0, 1],
        title="Accuracy by question type",
        text=df["Accuracy"].map(lambda x: f"{x:.2f}"),
    )
    fig.update_layout(height=440, legend_title_text="")
    st.plotly_chart(_dark(fig), width="stretch")


def _retrieval_chart(summaries: dict) -> None:
    rows = []
    for v in ORDER:
        s = summaries.get(v)
        if not s:
            continue
        rows.append(
            {
                "System": VARIANT_LABELS[v],
                "Hit@3": s.get("hit3", 0),
                "Hit@5": s.get("hit5", 0),
                "MRR": s.get("mrr", 0),
            }
        )
    if not rows:
        return
    df = pd.DataFrame(rows).melt(id_vars="System", var_name="Metric", value_name="Value")
    fig = px.bar(
        df,
        x="Metric",
        y="Value",
        color="System",
        color_discrete_map={VARIANT_LABELS[k]: COLORS[k] for k in COLORS},
        barmode="group",
        range_y=[0, 1],
        title="Retrieval quality (answerable)",
    )
    fig.update_layout(height=420, legend_title_text="")
    st.plotly_chart(_dark(fig), width="stretch")


def _table(summaries: dict) -> None:
    order = [v for v in ORDER if v in summaries]
    # Values are rounded up-front so no jinja2/Styler dependency is needed.
    df = pd.DataFrame(
        {
            VARIANT_LABELS[v]: {
                label: round(summaries[v][key], 3)
                if isinstance(summaries[v].get(key), (int, float))
                else None
                for label, key in METRIC_ROWS
            }
            for v in order
        }
    ).T
    st.dataframe(df, width="stretch")


def _drilldown() -> None:
    st.subheader("Per-question results")
    variants = [v for v in ORDER if load_result_rows(v)]
    if not variants:
        st.caption("No per-question rows available.")
        return
    variant = st.selectbox(
        "System", variants, format_func=lambda v: VARIANT_LABELS[v]
    )
    rows = load_result_rows(variant)
    df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "type": r["type"],
                "document": r["document_id"],
                "correct": r["correct"],
                "status": r["status"],
                "gate": r.get("gate_reason", ""),
                "citations_ok": f"{r.get('citation_correct', 0)}/{r.get('citation_total', 0)}",
                "hit@3": r.get("hit3"),
                "question": r["question"],
            }
            for r in rows
        ]
    )
    # hit@3 mixes floats with missing values; a "" fallback made the column
    # object dtype and crashed Arrow ("Could not convert '' with type str").
    df["hit@3"] = pd.to_numeric(df["hit@3"], errors="coerce")
    f1, f2, f3 = st.columns(3)
    with f1:
        only = st.selectbox("Show", ["All", "Incorrect only", "Refusals only"])
    with f2:
        tsel = st.multiselect(
            "Type", sorted(df["type"].unique()), default=sorted(df["type"].unique())
        )
    with f3:
        st.caption(f"{len(df)} questions in this run")

    view = df[df["type"].isin(tsel)]
    if only == "Incorrect only":
        view = view[~view["correct"]]
    elif only == "Refusals only":
        view = view[view["status"] != "answered"]
    st.dataframe(view, width="stretch", height=420, hide_index=True)

    if only == "Incorrect only" and len(view):
        with st.expander("Wrong answers with the expected answer"):
            by_id = {r["id"]: r for r in rows}
            for _, row in view.iterrows():
                r = by_id[row["id"]]
                st.markdown(f"**{r['id']}** — {r['question']}")
                st.markdown(f"- *expected:* {r.get('expected_answer', '')}")
                st.markdown(f"- *got:* {(r.get('answer') or '(refused)')[:400]}")
                st.divider()


def main() -> None:
    page_header(
        "Evaluation Dashboard",
        "Measured results for the two baselines and the final hybrid system on "
        "the 44-question gold set. Regenerate with "
        "`python -m src.evaluation.run_evaluation`.",
    )

    _retrieval_comparison()
    st.divider()
    st.subheader("Earlier three-system comparison")
    summary = load_results_summary()
    if not summary:
        _missing()

    st.caption(
        f"Gold set: `{config.GOLD_PATH.name}` · "
        f"development set (used for tuning only): `{config.DEV_PATH.name}` · "
        f"results written to `{config.RESULTS_DIR}`"
    )

    _overall_chart(summary)
    st.divider()
    _by_type_chart(summary)
    st.divider()
    _retrieval_chart(summary)
    st.divider()

    st.subheader("Metrics table")
    _table(summary)

    st.divider()
    _drilldown()

    st.divider()
    with st.expander("How these numbers were produced"):
        st.markdown(
            """
- **Gold set** — 44 questions (20 text, 12 table, 7 unanswerable, 5
  exception) written from manual page-by-page reads of the five PDFs; every
  answer carries verified page numbers.
- **Dev set** — 12 separate questions. All thresholds in
  `src/config.py::EVIDENCE_GATE` were selected on this set only.
- **Hit@k** — a hit counts when any of the top-k retrieved chunks lies on an
  expected page.
- **Correct refusal rate** — share of unanswerable/exception questions that
  were refused. **False refusal rate** — share of answerable questions that
  were wrongly refused.
- **Citation accuracy** — share of emitted citations whose page number is in
  the gold expected-page set. **Citation coverage** — share of answered
  questions with at least one correct citation.
- All three systems share the same evidence gate, the same prompts and the
  same citation verifier, so the only differences are the retriever and the
  chunking method.
"""
        )


if __name__ == "__main__":
    main()

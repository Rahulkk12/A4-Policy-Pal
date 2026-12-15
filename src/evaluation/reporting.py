"""Render evaluation results as Markdown (used by README and the app)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

_METRIC_ROWS = [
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

VARIANT_LABELS = {
    "bm25": "BM25 only (baseline)",
    "dense": "Dense only (baseline)",
    "hybrid": "Hybrid RRF (final)",
}


def load_summary(path: Path) -> Dict[str, Dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def comparison_table(summaries: Dict[str, Dict]) -> str:
    order = [v for v in ("bm25", "dense", "hybrid") if v in summaries]
    header = "| Metric | " + " | ".join(VARIANT_LABELS.get(v, v) for v in order) + " |"
    sep = "|---" * (len(order) + 1) + "|"
    lines = [header, sep]
    for label, key in _METRIC_ROWS:
        cells = []
        for v in order:
            val = summaries[v].get(key)
            cells.append(f"{val:.3f}" if isinstance(val, (int, float)) else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def by_type_table(summaries: Dict[str, Dict]) -> str:
    order = [v for v in ("bm25", "dense", "hybrid") if v in summaries]
    types = ["text", "table", "unanswerable", "exception"]
    header = "| Type | " + " | ".join(VARIANT_LABELS.get(v, v) for v in order) + " |"
    sep = "|---" * (len(order) + 1) + "|"
    lines = [header, sep]
    for t in types:
        cells = []
        for v in order:
            bt = summaries[v].get("by_type", {}).get(t)
            cells.append(f"{bt['accuracy']:.3f} (n={bt['count']})" if bt else "-")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(summaries: Dict[str, Dict]) -> str:
    parts = [
        "# Policy Pal evaluation results",
        "",
        "All numbers below are produced by `python -m src.evaluation.run_evaluation`",
        "on the gold set (`data/gold_questions.jsonl`). They are measured, not estimated.",
        "",
        "## Systems compared",
        "",
        "| System | Chunks | Retrieval |",
        "|---|---|---|",
        "| BM25 only (baseline) | fixed-size baseline | BM25 |",
        "| Dense only (baseline) | fixed-size baseline | cosine (MiniLM-L6-v2) |",
        "| Hybrid RRF (final) | structure/table-aware | BM25 + dense, RRF fusion |",
        "",
        "## Overall metrics",
        "",
        comparison_table(summaries),
        "",
        "## Accuracy by question type",
        "",
        by_type_table(summaries),
        "",
    ]
    return "\n".join(parts)

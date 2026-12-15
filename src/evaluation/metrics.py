"""Retrieval and answer metrics: Hit@k, accuracy by type, refusal rates."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence


def hit_at_k(retrieved_page_numbers: Sequence[int], expected_pages: Sequence[int], k: int) -> float:
    """1.0 if any of the top-k retrieved chunks lies on an expected page."""
    if not expected_pages:
        return 0.0
    top = list(retrieved_page_numbers)[:k]
    return 1.0 if any(p in expected_pages for p in top) else 0.0


def mrr(retrieved_page_numbers: Sequence[int], expected_pages: Sequence[int]) -> float:
    if not expected_pages:
        return 0.0
    for i, p in enumerate(retrieved_page_numbers, start=1):
        if p in expected_pages:
            return 1.0 / i
    return 0.0


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def aggregate(rows: List[Dict]) -> Dict:
    """Aggregate per-question rows into summary metrics.

    Each row carries: type, hit3, hit5, mrr (answerable rows only),
    answered, correct, refused, citation_ok (answered rows only).
    """
    answerable = [r for r in rows if r["type"] in ("text", "table")]
    refusal_expected = [
        r for r in rows if r.get("expected_behavior") == "refusal" or r["type"] in ("unanswerable", "exception")
    ]

    def subset(pred) -> List[Dict]:
        return [r for r in rows if pred(r)]

    by_type: Dict[str, Dict] = {}
    for t in ("text", "table", "unanswerable", "exception"):
        tr = subset(lambda r, t=t: r["type"] == t)
        if not tr:
            continue
        by_type[t] = {
            "count": len(tr),
            "accuracy": mean(1.0 if r["correct"] else 0.0 for r in tr),
            "refusal_rate": mean(1.0 if r["refused"] else 0.0 for r in tr),
            "hit3": mean(r.get("hit3", 0.0) for r in tr) if any("hit3" in r for r in tr) else None,
            "hit5": mean(r.get("hit5", 0.0) for r in tr) if any("hit5" in r for r in tr) else None,
        }

    answered = [r for r in answerable if r["answered"]]
    citation_rows = [r for r in answered if r.get("citation_total", 0) > 0]

    return {
        "count": len(rows),
        "hit3": mean(r.get("hit3", 0.0) for r in answerable),
        "hit5": mean(r.get("hit5", 0.0) for r in answerable),
        "mrr": mean(r.get("mrr", 0.0) for r in answerable),
        "accuracy": mean(1.0 if r["correct"] else 0.0 for r in rows),
        "answerable_accuracy": mean(1.0 if r["correct"] else 0.0 for r in answerable),
        "correct_refusal_rate": mean(
            1.0 if r["refused"] else 0.0 for r in refusal_expected
        ),
        # denominator is every answerable question: how often the system
        # declined to answer something it could have answered.
        "false_refusal_rate": mean(1.0 if r["refused"] else 0.0 for r in answerable),
        "citation_accuracy": mean(
            r.get("citation_correct", 0) / r["citation_total"] for r in citation_rows
        ),
        "citation_coverage": mean(
            1.0 if r.get("citation_correct", 0) > 0 else 0.0 for r in answered
        ),
        "answered_rate": mean(1.0 if r["answered"] else 0.0 for r in answerable),
        "by_type": by_type,
    }


def format_summary(summary: Dict) -> str:
    lines = [
        f"questions            : {summary['count']}",
        f"Hit@3                : {summary['hit3']:.3f}",
        f"Hit@5                : {summary['hit5']:.3f}",
        f"MRR                  : {summary['mrr']:.3f}",
        f"overall accuracy     : {summary['accuracy']:.3f}",
        f"answerable accuracy  : {summary['answerable_accuracy']:.3f}",
        f"correct refusal rate : {summary['correct_refusal_rate']:.3f}",
        f"false refusal rate   : {summary['false_refusal_rate']:.3f}",
        f"citation accuracy    : {summary['citation_accuracy']:.3f}",
        f"citation coverage    : {summary['citation_coverage']:.3f}",
    ]
    for t, m in summary["by_type"].items():
        lines.append(
            f"  {t:<13} n={m['count']:<3} acc={m['accuracy']:.3f} refuse={m['refusal_rate']:.3f}"
        )
    return "\n".join(lines)

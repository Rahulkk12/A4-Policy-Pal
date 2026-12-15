"""Score one generated answer against a gold question record.

Correctness rules (deliberately simple and auditable):

* ``text`` / ``table``  - every keyword group must appear in the answer text
  (case-insensitive); all groups required, any alternative within a group.
* ``unanswerable`` / ``exception`` - correct iff the system refused.
* Citation accuracy    - a citation is correct if its page number is on one of
  the gold ``expected_pages``; question-level citation accuracy is the share
  of verified citations that are correct.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip().lower()


def keyword_match(answer_text: str, groups: Sequence[Sequence[str]]) -> bool:
    """All groups must match; any alternative inside a group suffices."""
    if not groups:
        return False
    hay = _norm(answer_text)
    for group in groups:
        if not any(_norm(k) in hay for k in group):
            return False
    return True


def score_question(record: Dict, result_dict: Dict) -> Dict:
    """Turn a gold record + AnswerResult.to_dict() into a metric row."""
    qtype = record["type"]
    status = result_dict.get("status", "not_found")
    answered = status == "answered"
    refused = status in ("refusal", "not_found") or result_dict.get("mode") == "refusal"

    expected_behavior = record.get("expected_behavior", "answer")
    answer_text = ""
    if answered:
        payload = result_dict.get("payload", {})
        answer_text = str(payload.get("answer", ""))

    citations = result_dict.get("citations", []) or []
    expected_pages = set(record.get("expected_pages", []) or [])
    citation_correct = sum(
        1 for c in citations if int(c.get("page_number", -1)) in expected_pages
    )

    if expected_behavior == "refusal" or qtype in ("unanswerable", "exception"):
        correct = refused
    else:
        correct = answered and keyword_match(answer_text, record.get("answer_keywords", []))

    row = {
        "id": record["id"],
        "document_id": record["document_id"],
        "type": qtype,
        "question": record["question"],
        "status": status,
        "answered": answered,
        "refused": refused,
        "correct": bool(correct),
        "expected_behavior": expected_behavior,
        "citation_total": len(citations),
        "citation_correct": citation_correct,
        "latency_s": result_dict.get("latency_s", 0.0),
        "mode": result_dict.get("mode", ""),
        "provider": result_dict.get("provider", ""),
        "gate_reason": (result_dict.get("gate") or {}).get("reason", ""),
        "answer": answer_text[:600],
        "expected_answer": record.get("expected_answer", ""),
    }
    if qtype in ("text", "table") and expected_pages:
        coverage = _retrieved_coverage(result_dict)
        # A retrieved chunk counts as having surfaced a page when any of the
        # text it contains sits on that page: chunks are labelled with the
        # page they start on and routinely continue onto the next, so using
        # the label alone understated retrieval (see src/utils/page_map.py).
        row["hit3"] = 1.0 if any(expected_pages & cov for cov in coverage[:3]) else 0.0
        row["hit5"] = 1.0 if any(expected_pages & cov for cov in coverage[:5]) else 0.0
        row["mrr"] = next(
            (1.0 / i for i, cov in enumerate(coverage, start=1)
             if expected_pages & cov),
            0.0,
        )
        row["retrieved_pages"] = _retrieved_pages(result_dict)[:5]
    return row


def _retrieved_pages(result_dict: Dict) -> List[int]:
    pages: List[int] = []
    for ev in result_dict.get("evidence", []) or []:
        chunk = ev.get("chunk", {}) if isinstance(ev, dict) else {}
        page = chunk.get("page_number")
        if page is None and isinstance(ev, dict):
            page = ev.get("page_number")
        if page is not None:
            pages.append(int(page))
    return pages


def _retrieved_coverage(result_dict: Dict) -> List[Set[int]]:
    """Page set covered by each retrieved chunk, in rank order."""
    from src.utils.page_map import pages_covered

    coverage: List[Set[int]] = []
    for ev in result_dict.get("evidence", []) or []:
        chunk = ev.get("chunk", {}) if isinstance(ev, dict) else {}
        if not chunk and isinstance(ev, dict):
            chunk = ev
        if chunk:
            coverage.append(pages_covered(chunk))
    return coverage

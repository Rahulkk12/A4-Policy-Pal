"""Tune DEFINITIONAL_SECTION_BOOST — DEVELOPMENT SET ONLY.

    python -m scripts.tune_definitional_boost

Protocol: reads `data/dev_questions.jsonl` and never touches gold/holdout
for the CHOICE of boost.  For every candidate boost the script reports:

* dev answerable accuracy (answered AND keyword-matched),
* dev false refusals (answerables refused) and correct refusals
  (unanswerable/exception refused),
* dev Hit@3 / MRR of the hybrid retrieval,
* behaviour of the reproduced failure question (informational only - it is
  not part of the tuning set).

Pre-registered adoption rule (stated before any gold/holdout number is
looked at with the boost applied):

    adopt the smallest boost B > 1.0 such that
      (a) dev answerable accuracy >= boost 1.0 (control),
      (b) dev false refusals do not increase,
      (c) correct refusals do not decrease, and
      (d) the boost achieves ITS STATED PURPOSE: the reproduced failure
          question is answered with keyword-matched content (otherwise the
          boost is churn - it re-weights fusion for every query while
          leaving the defect it was built for untouched);
    if no B > 1.0 qualifies, keep 1.0 (control).
    then run gold and holdout ONCE as a report-only impact check and keep
    B only if neither set regresses.

Measured outcome (2026-12-16, after the page-furniture re-ingest):
    every candidate kept dev accuracy 8/8 and refusals 4/4, but dev MRR
    fell (0.679 -> 0.615..0.500), the target page reached the evidence
    only at 3.0, and NO candidate produced a keyword-matched answer for
    the reproduced failure -> (d) fails everywhere -> shipped 1.0.

The boost only re-weights RRF fusion of already-retrieved candidates; the
bm25/dense baseline variants never fuse and are therefore unaffected.
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

from src import config
from src.evaluation.answer_scoring import keyword_match
from src.evaluation.metrics import hit_at_k, mrr, mean
from src.pipeline import build_pipeline

DEV = "data/dev_questions.jsonl"
CANDIDATES = (1.0, 1.5, 2.0, 3.0)
REPRO_Q = (
    "What documents are required for opening a savings bank account "
    "for an individual?"
)


def _load(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _evaluate(boost: float, recs: List[Dict], repro: Dict) -> Tuple:
    config.DEFINITIONAL_SECTION_BOOST = boost
    pipe = build_pipeline("hybrid", force=True)

    ans_ok = false_refuse = correct_refuse = 0
    hits3, hits5, rrs = [], [], []
    answerables = [r for r in recs if r["type"] in ("text", "table")]
    refusals = [r for r in recs if r["type"] in ("unanswerable", "exception")]

    for rec in answerables:
        res = pipe.answer(rec["question"], rec["document_id"], force_extractive=True)
        matched = res.status == "answered" and keyword_match(
            str(res.payload.get("answer", "")), rec.get("answer_keywords", [])
        )
        ans_ok += bool(matched)
        false_refuse += res.status != "answered"
        pages = [e.chunk["page_number"] for e in res.evidence]
        hits3.append(hit_at_k(pages, rec.get("expected_pages", []), 3))
        hits5.append(hit_at_k(pages, rec.get("expected_pages", []), 5))
        rrs.append(mrr(pages, rec.get("expected_pages", [])))

    for rec in refusals:
        res = pipe.answer(rec["question"], rec["document_id"], force_extractive=True)
        correct_refuse += res.status != "answered"

    rres = pipe.answer(REPRO_Q, repro.get("document_id", "rbi_kyc"),
                       force_extractive=True)
    rpages = [e.chunk["page_number"] for e in rres.evidence]
    repro_ok = rres.status == "answered" and keyword_match(
        str(rres.payload.get("answer", "")), repro.get("answer_keywords", [])
    )
    repro_info = (
        f"status={rres.status} p8_in_evidence={8 in rpages} "
        f"keyword_match={repro_ok}"
    )
    return (
        ans_ok, len(answerables), false_refuse,
        correct_refuse, len(refusals),
        mean(hits3), mean(hits5), mean(rrs), repro_info,
    )


def main() -> int:
    recs = _load(DEV)
    adv = {r["question"]: r for r in _load("data/adversarial_questions.jsonl")}
    repro = adv.get(REPRO_Q, {})

    print(f"dev questions: {len(recs)}   candidates: {CANDIDATES}")
    print("\nboost  ans_acc  false_ref  corr_ref  Hit@3   Hit@5   MRR    repro")
    results: Dict[float, Tuple] = {}
    for boost in CANDIDATES:
        row = _evaluate(boost, recs, repro)
        results[boost] = row
        ans_ok, n_ans, fr, cr, n_ref, h3, h5, rr, repro_info = row
        print(
            f"{boost:<6} {ans_ok:>2}/{n_ans:<4} {fr:>2}/{n_ans:<8} "
            f"{cr:>2}/{n_ref:<8} {h3:.3f}  {h5:.3f}  {rr:.3f}  {repro_info}"
        )

    control = results[1.0]
    eligible = [
        b for b in CANDIDATES
        if b > 1.0                       # only a real boost can be adopted
        and results[b][0] >= control[0]      # (a) no accuracy loss
        and results[b][2] <= control[2]     # (b) no new false refusals
        and results[b][3] >= control[3]     # (c) no lost correct refusals
        and results[b][8].endswith("keyword_match=True")  # (d) purpose met
    ]
    best = min(eligible) if eligible else 1.0
    print(
        f"\npre-registered rule -> boost = {best}"
        + (" (control kept: no candidate met all of (a)-(d))" if best == 1.0 else "")
    )
    print("next: set src/config.py::DEFINITIONAL_SECTION_BOOST, then run")
    print("      gold + holdout ONCE as a report-only impact check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tune the extractive sentence selector — DEVELOPMENT SET ONLY.

    python -m scripts.tune_selector [--questions data/dev_questions.jsonl]

Protocol: run on `data/dev_questions.jsonl` only; the gold set is reserved
for the final reported measurement.  Compares the shipped selector
(IDF-weighted, sqrt-normalised, greedy set cover) against the raw token
overlap it replaced.

Outcome: shipped 8/8 vs raw baseline 7/8 on the eight answerable dev
questions, at the same answer length (3 sentences).
"""
from __future__ import annotations

import argparse
import json
from typing import List

from src.evaluation.answer_scoring import keyword_match
from src.generation.extractive_selector import (
    build_idf,
    question_terms,
    select_sentences,
    split_candidates,
)
from src.pipeline import get_pipeline

# The strategy the selector replaced, kept here as a reference baseline.
def _raw_baseline(question: str, evidence, top_n: int = 3) -> str:
    from src.retrieval.hybrid_retriever import CONTENT_STOP

    q_set = {
        t
        for t in __import__("re").findall(r"[a-z0-9%₹][a-z0-9₹%.,'-]*", question.lower())
        if len(t) > 2 and t not in {"the", "and", "for", "with", "this", "that"}
    }
    best: List[tuple] = []
    for ev in evidence:
        for sent in split_candidates(ev.chunk["text"]):
            if len(sent) < 25:
                continue
            toks = set(
                __import__("re").findall(r"[a-z0-9%₹][a-z0-9₹%.,'-]*", sent.lower())
            )
            overlap = len(q_set & toks)
            if overlap:
                best.append((overlap, len(sent), sent))
    best.sort(key=lambda x: (-x[0], x[1]))
    out, seen = [], set()
    for _, _, sent in best:
        if sent in seen:
            continue
        seen.add(sent)
        out.append(sent)
        if len(out) >= top_n:
            break
    return " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/dev_questions.jsonl")
    ap.add_argument("--variant", default="hybrid")
    args = ap.parse_args()

    recs = [
        json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()
    ]
    answerable = [r for r in recs if r["type"] in ("text", "table")]
    pipe = get_pipeline(args.variant)

    shipped = []
    baseline = []
    lengths = []
    for rec in answerable:
        res = pipe.answer(rec["question"], rec["document_id"])
        groups = rec.get("answer_keywords", [])

        shipped_ans = res.payload.get("answer", "") if res.status == "answered" else ""
        shipped_ok = res.status == "answered" and keyword_match(shipped_ans, groups)
        shipped.append(shipped_ok)
        lengths.append(len(shipped_ans))

        bm25 = pipe.retriever.bm25
        idf_of = build_idf(question_terms(rec["question"]), bm25, rec["document_id"])
        picked = select_sentences(rec["question"], res.evidence, idf_of)
        picked_txt = " ".join(s for s, _ in picked)
        picked_ok = bool(picked) and keyword_match(picked_txt, groups)
        baseline_ok = keyword_match(
            _raw_baseline(rec["question"], res.evidence), groups
        )
        baseline.append(baseline_ok)

        flag = "OK " if shipped_ok else "FAIL"
        print(
            f"{rec['id']:<9} {rec['type']:<6} shipped={flag} raw={'Y' if baseline_ok else '.'}"
            f"  sentences={len(picked)} chars={len(shipped_ans)}"
        )

    print(
        f"\nshipped selector : {sum(shipped)}/{len(shipped)}   "
        f"avg chars={sum(lengths)//max(len(lengths),1)}"
    )
    print(f"raw baseline     : {sum(baseline)}/{len(baseline)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

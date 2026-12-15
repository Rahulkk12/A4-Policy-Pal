"""Tune EVIDENCE_GATE['min_idf_coverage'] — DEVELOPMENT SET ONLY.

    python -m scripts.tune_gate

Protocol: this script reads `data/dev_questions.jsonl` and never touches
`data/gold_questions.jsonl`.  It prints the threshold-independent IDF
coverage of every dev question, then sweeps the threshold looking for the
point that refuses the unanswerable/exception questions without producing a
single false refusal.

Outcome (recorded in src/config.py::EVIDENCE_GATE):
    answerable   min idf_coverage = 0.837
    unanswerable max idf_coverage = 0.501
    exceptions   idf_coverage     = 0.000
    -> clean gap; threshold set at the mid-gap, 0.65
"""
from __future__ import annotations

import json

from src import config
from src.pipeline import get_pipeline

DEV = "data/dev_questions.jsonl"
THRESHOLDS = (
    [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
    + [round(0.61 + i * 0.01, 2) for i in range(20)]  # 0.61 .. 0.80
)


def main() -> int:
    recs = [json.loads(l) for l in open(DEV, encoding="utf-8") if l.strip()]
    pipe = get_pipeline("hybrid")

    # --- raw diagnostics, threshold-independent -----------------------
    print("idf_coverage per dev question (before any thresholding):")
    rows = []
    for rec in recs:
        res = pipe.answer(rec["question"], rec["document_id"])
        d = res.diagnostics
        rows.append(
            (rec["id"], rec["type"], d.get("idf_coverage", 0.0),
             d.get("max_dense", 0.0), d.get("coverage", 0.0))
        )
    for qid, t, ic, dc, cov in sorted(rows, key=lambda r: r[2]):
        print(f"  {qid:<9} {t:<13} idf_cov={ic:.3f} dense={dc:.3f} cov={cov:.3f}")

    ans = [r for r in recs if r["type"] in ("text", "table")]
    unans = [r for r in recs if r["type"] == "unanswerable"]
    exc = [r for r in recs if r["type"] == "exception"]

    print("\nthreshold  ans_correct  false_refuse  unans_refuse  exc_refuse")
    best = None
    for th in THRESHOLDS:
        config.EVIDENCE_GATE["min_idf_coverage"] = th
        pipe2 = get_pipeline("hybrid")  # rebuild so gate is re-read
        a_ok = a_ref = u_ref = e_ref = 0
        for rec in ans:
            res = pipe2.answer(rec["question"], rec["document_id"])
            if res.status == "answered":
                a_ok += 1
            if res.status != "answered":
                a_ref += 1
        for rec in unans:
            res = pipe2.answer(rec["question"], rec["document_id"])
            if res.status != "answered":
                u_ref += 1
        for rec in exc:
            res = pipe2.answer(rec["question"], rec["document_id"])
            if res.status != "answered":
                e_ref += 1
        print(
            f"{th:<10} {a_ok:>2}/{len(ans):<9} {a_ref:>2}/{len(ans):<12} "
            f"{u_ref:>2}/{len(unans):<12} {e_ref:>2}/{len(exc)}"
        )
        # objective: max refusals of unanswerable+exception, zero false refusals
        score = (u_ref + e_ref, -a_ref)
        if best is None or score > best[0]:
            best = (score, th, a_ok, a_ref, u_ref, e_ref)

    print(
        f"\nbest on dev: threshold={best[1]}  answerable={best[2]}/{len(ans)} "
        f"false_refusals={best[3]}  unans_refused={best[4]}/{len(unans)} "
        f"exc_refused={best[5]}/{len(exc)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

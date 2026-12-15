"""Run the full evaluation: three systems x gold set -> metrics + raw rows.

Usage::

    python -m src.evaluation.run_evaluation                  # all variants
    python -m src.evaluation.run_evaluation --variant hybrid
    python -m src.evaluation.run_evaluation --questions data/dev_questions.jsonl

Outputs (written to artifacts/results/):
    results_<variant>.json   summary metrics + per-question rows
    results_<variant>.jsonl  one row per question (flat, for the dashboard)
    summary.json             all variants side by side
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

from src import config
from src.evaluation.answer_scoring import score_question
from src.evaluation.metrics import aggregate, format_summary
from src.pipeline import VARIANTS, get_pipeline

logger = logging.getLogger(__name__)


def load_questions(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate_variant(variant: str, questions: List[Dict]) -> Dict:
    pipe = get_pipeline(variant)
    if not pipe.ready:
        raise RuntimeError(f"pipeline '{variant}' unavailable: {pipe.error}")

    rows: List[Dict] = []
    t0 = time.time()
    for rec in questions:
        result = pipe.answer(rec["question"], rec["document_id"])
        row = score_question(rec, result.to_dict())
        rows.append(row)

    summary = aggregate(rows)
    summary["variant"] = variant
    summary["chunk_method"] = pipe.chunk_method
    summary["wall_time_s"] = round(time.time() - t0, 1)
    return {"variant": variant, "summary": summary, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Policy Pal evaluation runner")
    ap.add_argument("--variant", choices=list(VARIANTS), action="append", default=None)
    ap.add_argument(
        "--questions",
        default=str(config.GOLD_PATH),
        help="JSONL of gold questions (default: data/gold_questions.jsonl)",
    )
    ap.add_argument("--out", default=str(config.RESULTS_DIR))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    questions = load_questions(Path(args.questions))
    variants = args.variant or list(VARIANTS)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, Dict] = {}
    stem = Path(args.questions).stem  # gold_questions / dev_questions

    for variant in variants:
        logger.info("Evaluating '%s' on %d questions ...", variant, len(questions))
        res = evaluate_variant(variant, questions)
        summary = res["summary"]
        all_summaries[variant] = summary

        with open(out_dir / f"{stem}_{variant}.json", "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        with open(out_dir / f"{stem}_{variant}.jsonl", "w", encoding="utf-8") as fh:
            for row in res["rows"]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"\n=== {variant} ({summary['chunk_method']} chunks) ===")
        print(format_summary(summary))

    with open(out_dir / f"{stem}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {len(variants)} result files to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

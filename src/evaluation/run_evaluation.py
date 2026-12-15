"""Run the full evaluation: three systems x gold set -> metrics + raw rows.

Usage::

    python -m src.evaluation.run_evaluation                  # all variants
    python -m src.evaluation.run_evaluation --variant hybrid
    python -m src.evaluation.run_evaluation --questions data/dev_questions.jsonl

Generation is **forced extractive** by default: every reported number in this
project was produced that way, and with an LLM key present in the environment
the generator would otherwise silently call it (making results depend on
network, quota and model version).  ``--llm`` opts into an LLM run explicitly;
such rows are labelled ``mode=llm`` and are never the source of reported
figures.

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
from collections import Counter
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


def evaluate_variant(
    variant: str, questions: List[Dict], force_extractive: bool = True
) -> Dict:
    pipe = get_pipeline(variant)
    if not pipe.ready:
        raise RuntimeError(f"pipeline '{variant}' unavailable: {pipe.error}")

    rows: List[Dict] = []
    t0 = time.time()
    for rec in questions:
        result = pipe.answer(
            rec["question"], rec["document_id"], force_extractive=force_extractive
        )
        row = score_question(rec, result.to_dict())
        rows.append(row)

    summary = aggregate(rows)
    summary["variant"] = variant
    summary["chunk_method"] = pipe.chunk_method
    summary["generation_mode"] = "extractive" if force_extractive else "llm-requested"
    summary["generation_modes"] = dict(Counter(r.get("mode") for r in rows))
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
    ap.add_argument(
        "--llm",
        action="store_true",
        help="Use the configured LLM instead of the extractive fallback "
        "(off by default: reported metrics are extractive-only by protocol)",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.llm:
        print(
            "!! --llm requested: answers will come from the configured language "
            "model when it responds, falling back to extractive otherwise.\n"
            "!! These results are NOT the extractive-only figures reported in "
            "README.md / AI_DISCLOSURE.md."
        )
    else:
        print("generation: extractive (forced — no external LLM will be called)")

    questions = load_questions(Path(args.questions))
    variants = args.variant or list(VARIANTS)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, Dict] = {}
    stem = Path(args.questions).stem  # gold_questions / dev_questions

    for variant in variants:
        logger.info("Evaluating '%s' on %d questions ...", variant, len(questions))
        res = evaluate_variant(variant, questions, force_extractive=not args.llm)
        summary = res["summary"]
        all_summaries[variant] = summary

        with open(out_dir / f"{stem}_{variant}.json", "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        with open(out_dir / f"{stem}_{variant}.jsonl", "w", encoding="utf-8") as fh:
            for row in res["rows"]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"\n=== {variant} ({summary['chunk_method']} chunks, "
              f"generation={summary['generation_mode']}) ===")
        print(format_summary(summary))
        print(f"generation modes: {summary['generation_modes']}")

    with open(out_dir / f"{stem}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {len(variants)} result files to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

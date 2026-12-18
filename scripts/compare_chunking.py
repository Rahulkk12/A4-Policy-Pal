"""Compare fixed-size and structure-aware chunks with the same BM25 retriever.

    python -m scripts.compare_chunking
    python -m scripts.compare_chunking --questions data/gold_questions.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from src import config
from src.retrieval.bm25_retriever import BM25Retriever
from src.utils.page_map import pages_covered


def _read_jsonl(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _evaluate(chunks_path: Path, questions: List[Dict]) -> Dict[str, Dict[str, float]]:
    retriever = BM25Retriever(_read_jsonl(chunks_path))
    rows: Dict[str, List[Dict[str, float]]] = {}
    for question in questions:
        expected = set(question.get("expected_pages") or [])
        if not expected or question.get("type") not in {"text", "table"}:
            continue
        results = retriever.search(
            question["question"], question["document_id"], top_k=5
        )
        retrieved_pages = [
            pages_covered(result["chunk"]) for result in results
        ]
        hit3 = any(expected.intersection(pages) for pages in retrieved_pages[:3])
        hit5 = any(expected.intersection(pages) for pages in retrieved_pages[:5])
        row = {"hit3": float(hit3), "hit5": float(hit5)}
        rows.setdefault(question["type"], []).append(row)
        rows.setdefault("answerable", []).append(row)

    return {
        question_type: {
            metric: sum(row[metric] for row in values) / len(values)
            for metric in ("hit3", "hit5")
        }
        for question_type, values in rows.items()
        if values
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        default=str(config.ROOT / "data" / "holdout_questions.jsonl"),
    )
    args = parser.parse_args(argv)
    questions = _read_jsonl(Path(args.questions))
    strategies = {
        "fixed-size": config.PROCESSED_DIR / "chunks_baseline.jsonl",
        "structure-aware": config.CHUNKS_PATH,
    }
    results = {
        name: _evaluate(path, questions)
        for name, path in strategies.items()
    }

    question_types = sorted(
        {kind for strategy in results.values() for kind in strategy}
    )
    print(f"BM25-only comparison; questions: {args.questions}")
    print("Both strategies use identical BM25 parameters and page-aware scoring.")
    for question_type in question_types:
        print(f"\n{question_type}")
        for name, metrics in results.items():
            values = metrics[question_type]
            print(
                f"  {name:16s} Hit@3={values['hit3']:.3f} "
                f"Hit@5={values['hit5']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

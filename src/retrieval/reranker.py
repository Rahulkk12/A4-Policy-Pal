"""Rank fused passages using query terms, headings and their original rank."""

from __future__ import annotations

from typing import Callable, Sequence

from src import config
from src.retrieval.tokenizer import tokenize


def rerank(query_terms: Sequence[str], evidence: Sequence, idf: Callable[[str], float]) -> list:
    """Keep fusion rank as a prior and reward distinctive terms near each other."""
    if not evidence or not query_terms:
        return list(evidence)
    terms = set(query_terms)
    weights = {term: max(0.01, idf(term)) for term in terms}
    total = sum(weights.values())
    prior = {e.chunk["chunk_id"]: 1 / (1 + i / 6) for i, e in enumerate(evidence)}
    lexical_weight = config.RERANK_LEXICAL_WEIGHT

    def score(e):
        tokens = tokenize(e.chunk.get("text", ""))
        present = terms.intersection(tokens)
        coverage = sum(weights[t] for t in present) / total
        heading = set(tokenize(str(e.chunk.get("section") or "")))
        heading_match = sum(weights[t] for t in terms & heading) / total
        positions = [i for i, token in enumerate(tokens) if token in present]
        proximity = 0.0
        if len(present) > 1 and positions:
            proximity = min(1.0, (len(present) - 1) * 8 / max(1, positions[-1] - positions[0]))
        lexical = 0.80 * coverage + 0.10 * heading_match + 0.10 * proximity
        return (1 - lexical_weight) * prior[e.chunk["chunk_id"]] + lexical_weight * lexical

    return sorted(evidence, key=score, reverse=True)

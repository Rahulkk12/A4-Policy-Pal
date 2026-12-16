"""Reciprocal Rank Fusion (RRF).

RRF(d) = sum over retrievers of 1 / (k + rank_k(d)), with k = 60.

RRF needs no score calibration, which is exactly why it is used to combine
BM25 (unbounded scores) with cosine similarity (bounded scores).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

DEFAULT_K = 60


def rrf_score(ranks_per_retriever: Iterable[Sequence[int]], k: int = DEFAULT_K) -> float:
    """Sum of 1/(k+rank) over the given 0-based rank lists."""
    return sum(1.0 / (k + r) for r in ranks_per_retriever)


def rrf_fuse(
    ranked_ids: Dict[str, Sequence[str]],
    k: int = DEFAULT_K,
    top_n: int | None = None,
    weights: Dict[str, float] | None = None,
) -> List[Tuple[str, float, Dict[str, int]]]:
    """Fuse several rankings (retriever name -> ordered ids).

    Returns ``[(chunk_id, rrf_score, {retriever: 0-based rank}), ...]``
    sorted by descending score, ties broken by best single-retriever rank then
    by chunk id so the output is fully deterministic.

    ``weights`` optionally maps chunk id -> multiplier applied to that
    chunk's contribution in every ranking it appears in (default 1.0).
    """
    scores: Dict[str, float] = {}
    ranks: Dict[str, Dict[str, int]] = {}
    for name, ids in ranked_ids.items():
        seen: set = set()
        for position, cid in enumerate(ids):
            if cid in seen:
                continue  # a retriever must not double-count the same chunk
            seen.add(cid)
            w = 1.0 if weights is None else weights.get(cid, 1.0)
            scores[cid] = scores.get(cid, 0.0) + w / (k + position)
            ranks.setdefault(cid, {})[name] = position

    ordered = sorted(
        scores.items(),
        key=lambda kv: (
            -kv[1],
            min(ranks[kv[0]].values()),
            kv[0],
        ),
    )
    out = [(cid, sc, ranks[cid]) for cid, sc in ordered]
    return out[:top_n] if top_n else out

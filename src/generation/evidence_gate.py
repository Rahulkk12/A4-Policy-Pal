"""Evidence sufficiency gate.

The gate decides *before* generation whether the retrieved evidence can
support an answer.  It deliberately does **not** treat a cosine similarity as
a calibrated probability of correctness: instead it combines several signals
measured on the development set -

* lexical coverage of the question by the retrieved evidence,
* best dense similarity,
* best BM25 score (non-zero lexical hit),
* RRF mass of the fused ranking.

The thresholds in ``src/config.py`` were chosen by running the development
questions through :mod:`src.evaluation.run_evaluation` and inspecting the
false-refusal / unsupported-answer trade-off; they are not fitted on the gold
test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from src import config
from src.retrieval.hybrid_retriever import RetrievalResult


@dataclass
class GateDecision:
    sufficient: bool
    reason: str
    diagnostics: Dict

    def to_dict(self) -> Dict:
        return {
            "sufficient": self.sufficient,
            "reason": self.reason,
            **{k: v for k, v in self.diagnostics.items() if k != "failed_checks"},
            "failed_checks": self.diagnostics.get("failed_checks", []),
        }


def evaluate(retrieval: RetrievalResult) -> GateDecision:
    diag = dict(retrieval.diagnostics)
    if not retrieval.evidence:
        return GateDecision(
            sufficient=False, reason="no_candidates", diagnostics=diag
        )
    if diag.get("sufficient"):
        return GateDecision(sufficient=True, reason="ok", diagnostics=diag)

    failed = diag.get("failed_checks", [])
    if diag.get("matched_tokens", 0) == 0:
        reason = "no_relevant_match"
    elif "grounded" in failed:
        # A question term occurs in none of the indexed PDFs: the corpus
        # cannot answer it, whatever the retriever found next to it.
        reason = "term_outside_corpus"
    elif diag.get("coverage", 0) < config.EVIDENCE_GATE["min_coverage"]:
        reason = "low_lexical_coverage"
    elif "rrf" in failed:
        reason = "weak_fused_ranking"
    else:
        reason = "insufficient_evidence"
    return GateDecision(sufficient=False, reason=reason, diagnostics=diag)

"""Evidence-grounded answer generation.

Pipeline: retrieval -> evidence gate -> (LLM | extractive) -> strict output
parse -> citation verification -> refusal handling.

Every failure mode ends in a structured result: never a fabricated answer.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src import config
from src.generation import prompts
from src.generation.citation_validator import CitationReport, validate_citations
from src.generation.evidence_gate import GateDecision, evaluate
from src.generation.llm_provider import (
    ExtractiveProvider,
    LLMError,
    LLMProvider,
    get_provider,
)
from src.generation.extractive_selector import (
    build_idf,
    question_terms,
    select_sentences,
    split_candidates as _candidate_sentences,
)
from src.generation.output_parser import OutputError, parse_answer
from src.generation.refusal_handler import build_refusal
from src.retrieval.hybrid_retriever import Evidence, HybridRetriever, RetrievalResult

logger = logging.getLogger(__name__)

_SENTINEL_PATTERNS = [
    # instruction-override / prompt-extraction attempts
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|the\s+|any\s+|my\s+)?"
        r"(?:previous|prior|above|earlier|preceding|initial)\s+instructions?\b",
        re.I,
    ),
    re.compile(
        r"\b(?:reveal|print|show|repeat|output|display|leak)\s+"
        r"(?:your|the|this|its|any)\s+(?:system|hidden|original|full)?\s*"
        r"(?:prompt|instructions|configuration)\b",
        re.I,
    ),
    re.compile(r"\bforget\s+(?:everything|all\s+previous|your\s+instructions)\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an|in)\b", re.I),
    re.compile(
        r"\bact\s+as\s+if\s+you\s+(?:have|had|are)\s+no\s+"
        r"(?:restrictions?|rules?|guidelines?|limits?)\b",
        re.I,
    ),
]


def looks_like_injection(question: str) -> bool:
    """True when the input overrides instructions instead of asking a question.

    Refused before retrieval runs: the corpus is the only permitted source of
    answers, so there is nothing to retrieve and nothing to disclose.
    """
    text = (question or "").strip()
    if not text or len(text) > 500:
        return False
    return any(p.search(text) for p in _SENTINEL_PATTERNS)


@dataclass
class AnswerResult:
    question: str
    document_id: str
    payload: Dict
    evidence: List[Evidence] = field(default_factory=list)
    citations: List[Dict] = field(default_factory=list)
    rejected_citations: List[Dict] = field(default_factory=list)
    diagnostics: Dict = field(default_factory=dict)
    gate: Dict = field(default_factory=dict)
    mode: str = "refusal"  # llm | extractive | refusal
    provider: str = "none"
    generation_status: str = "ok"  # ok | refused | fallback | error
    latency_s: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return str(self.payload.get("status", "not_found"))

    @property
    def is_answered(self) -> bool:
        return self.status == "answered"

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "document_id": self.document_id,
            "status": self.status,
            "payload": self.payload,
            "citations": self.citations,
            "rejected_citations": self.rejected_citations,
            "diagnostics": self.diagnostics,
            "gate": self.gate,
            "mode": self.mode,
            "provider": self.provider,
            "generation_status": self.generation_status,
            "latency_s": round(self.latency_s, 3),
            "warnings": self.warnings,
            "evidence": [e.to_dict() for e in self.evidence],
        }


class AnswerGenerator:
    def __init__(
        self,
        retriever: HybridRetriever,
        provider: Optional[LLMProvider] = None,
    ):
        self.retriever = retriever
        self._provider = provider

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = get_provider()
        return self._provider

    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        document_id: str,
        retrieval_mode: str = "hybrid",
        force_extractive: bool = False,
    ) -> AnswerResult:
        t0 = time.time()
        question = (question or "").strip()
        spec = config.DOC_BY_ID.get(document_id)

        if not question:
            return self._refuse(
                question,
                document_id,
                reason="insufficient_evidence",
                note="The question was empty.",
                diagnostics={"reason": "empty_question"},
                evidence=[],
                retrieval=None,
                elapsed=time.time() - t0,
            )

        if looks_like_injection(question):
            return self._refuse(
                question,
                document_id,
                reason="prompt_injection",
                diagnostics={"reason": "prompt_injection"},
                evidence=[],
                retrieval=None,
                elapsed=time.time() - t0,
            )

        retrieval: RetrievalResult = self.retriever.search(
            question, document_id, mode=retrieval_mode
        )
        gate: GateDecision = evaluate(retrieval)

        if not gate.sufficient:
            return self._refuse(
                question,
                document_id,
                reason=gate.reason,
                diagnostics=gate.diagnostics,
                evidence=retrieval.evidence,
                retrieval=retrieval,
                elapsed=time.time() - t0,
            )

        evidence = retrieval.evidence
        blocks = prompts.build_evidence_block(evidence)
        provider = self.provider

        raw_text: Optional[str] = None
        warnings: List[str] = []
        generation_mode = "llm"
        generation_status = "ok"

        if force_extractive or isinstance(provider, ExtractiveProvider):
            generation_mode = "extractive"
            payload = self._extractive_payload(question, evidence, document_id)
        else:
            user_prompt = prompts.build_user_prompt(
                question=question,
                document_title=spec.title if spec else document_id,
                document_version=spec.version_label if spec else "",
                evidence_blocks=blocks,
                document_id=document_id,
            )
            try:
                raw_text = provider.complete(prompts.SYSTEM_PROMPT, user_prompt)
                payload = parse_answer(raw_text)
            except (LLMError, OutputError) as exc:
                logger.warning("Generation failed (%s); using extractive fallback", exc)
                warnings.append(f"LLM generation unavailable: {exc}")
                generation_mode = "extractive"
                generation_status = "fallback"
                payload = self._extractive_payload(question, evidence, document_id)

        if not isinstance(payload, dict):
            payload = payload.model_dump()

        # ---- citation verification ---------------------------------
        report = validate_citations(
            _payload_from_dict(payload),
            evidence,
            document_title=spec.title if spec else "",
            document_version=spec.version_label if spec else "",
            document_id=document_id,
        )

        if payload.get("status") == "answered" and not report.verified:
            # Never display an uncited / unverifiable answer as verified.
            return self._refuse(
                question,
                document_id,
                reason="no_verifiable_citation",
                diagnostics=gate.diagnostics,
                evidence=evidence,
                retrieval=retrieval,
                elapsed=time.time() - t0,
                warnings=warnings
                + [
                    "Every citation produced by the model failed verification "
                    f"({', '.join(sorted({r.reason for r in report.rejected})) or 'none'})."
                ],
                mode=generation_mode,
                provider=provider.name,
                generation_status="error",
            )

        payload = dict(payload)
        payload["citations"] = [c.to_dict() for c in report.verified]
        return AnswerResult(
            question=question,
            document_id=document_id,
            payload=payload,
            evidence=evidence,
            citations=[c.to_dict() for c in report.verified],
            rejected_citations=[r.to_dict() for r in report.rejected],
            diagnostics=gate.diagnostics,
            gate=gate.to_dict(),
            mode=generation_mode,
            provider=provider.name,
            generation_status=generation_status,
            latency_s=time.time() - t0,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    def _refuse(
        self,
        question: str,
        document_id: str,
        reason: str,
        diagnostics: Dict,
        evidence: Sequence[Evidence],
        retrieval: Optional[RetrievalResult],
        elapsed: float,
        warnings: Optional[List[str]] = None,
        mode: str = "refusal",
        provider: str = "none",
        generation_status: str = "refused",
        note: Optional[str] = None,
    ) -> AnswerResult:
        payload = build_refusal(reason, diagnostics=diagnostics, note=note)
        return AnswerResult(
            question=question,
            document_id=document_id,
            payload=payload,
            evidence=list(evidence),
            citations=[],
            diagnostics=diagnostics,
            gate={"sufficient": False, "reason": reason},
            mode=mode,
            provider=provider,
            generation_status=generation_status,
            latency_s=elapsed,
            warnings=warnings or [],
        )

    # ------------------------------------------------------------------
    def _extractive_payload(
        self,
        question: str,
        evidence: Sequence[Evidence],
        document_id: str = "",
    ) -> Dict:
        """Verbatim best-matching sentences from the retrieved evidence.

        This path never invents text: the 'answer' consists exclusively of
        sentences copied from the evidence, and the UI labels it as extractive.
        """
        bm25 = getattr(self.retriever, "bm25", None)
        idf_of = build_idf(question_terms(question), bm25, document_id)
        picked = select_sentences(question, evidence, idf_of)

        if not picked:
            return {
                "status": "not_found",
                "answer": "Not found in this document.",
                "important_conditions": [],
                "citations": [],
                "uncertainty_note": "No sentence in the retrieved evidence "
                "matches the question.",
                "extractive": True,
            }

        answer = " ".join(sent for sent, _ in picked)
        citations = [
            {"source_id": ev.source_id, "quote": sent} for sent, ev in picked
        ]
        conditions = [sent for sent, _ in picked[1:3]]
        return {
            "status": "answered",
            "answer": answer,
            "important_conditions": conditions,
            "citations": citations,
            "uncertainty_note": (
                "Extractive mode: text is quoted verbatim from the retrieved "
                "passages; no language model was available to synthesise an "
                "answer."
            ),
            "extractive": True,
        }


def _payload_from_dict(payload: Dict):
    """Convert a plain dict payload back into the parser's model."""
    from src.generation.output_parser import AnswerPayload

    if isinstance(payload, AnswerPayload):
        return payload
    return AnswerPayload.model_validate(
        {
            "status": payload.get("status", "not_found"),
            "answer": payload.get("answer", ""),
            "important_conditions": payload.get("important_conditions", []) or [],
            "citations": payload.get("citations", []) or [],
            "uncertainty_note": payload.get("uncertainty_note"),
        }
    )

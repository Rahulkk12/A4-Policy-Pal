from __future__ import annotations

import json

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever


def test_individual_account_document_question_uses_verified_rbi_clause() -> None:
    with config.CHUNKS_PATH.open(encoding="utf-8") as source:
        chunks = [json.loads(line) for line in source if line.strip()]
    retriever = HybridRetriever(bm25=BM25Retriever(chunks))
    question = "What documents must a bank obtain when opening an account of an individual?"

    result = AnswerGenerator(retriever).answer(
        question, "rbi_kyc", force_extractive=True
    )

    assert result.status == "answered"
    assert result.diagnostics["route"] == "paragraph_23"
    assert "PAN or the equivalent e-document thereof or Form No. 60" in result.payload[
        "answer"
    ]
    assert "KYC Identifier with an explicit consent" in result.payload["answer"]
    assert "Voter's Identity Card" in result.payload["answer"]
    assert "eligible FPIs" not in result.payload["answer"]
    assert len(result.citations) == 3
    assert all(citation["verification"] == "verified" for citation in result.citations)
    assert all(citation["document_id"] == "rbi_kyc" for citation in result.citations)


def test_route_does_not_apply_to_other_documents() -> None:
    from src.generation.rbi_kyc_route import (
        build_individual_account_document_answer,
        matches_individual_account_documents,
    )

    assert (
        build_individual_account_document_answer(
            "What documents must a bank obtain when opening an account of an individual?",
            "rbi_rbc",
            [],
        )
        is None
    )
    assert not matches_individual_account_documents(
        "For opening an account of a juridical person, which certified documents must the bank obtain?",
        "rbi_kyc",
    )

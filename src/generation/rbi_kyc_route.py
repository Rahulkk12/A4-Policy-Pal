"""Exact-source route for RBI KYC individual-account document questions.

The RBI directions put this answer in a numbered CDD clause whose wording is
poorly served by generic keyword retrieval. This route supplies the clause and
the OVD definition as evidence, while keeping every legal statement verbatim.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from src.retrieval.hybrid_retriever import Evidence


_WS = re.compile(r"\s+")


def _flat(text: str) -> str:
    return _WS.sub(" ", text or "").strip()


def matches_individual_account_documents(question: str, document_id: str) -> bool:
    """Recognize questions answered by RBI KYC Directions paragraph 23."""
    if document_id != "rbi_kyc":
        return False
    q = (question or "").lower()
    about_person = bool(re.search(r"\b(individual|personal)\b", q))
    about_account = bool(re.search(r"\b(account|banking)\b", q))
    asks_documents = bool(re.search(r"\b(document|documents|paperwork|kyc)\b", q))
    asks_opening = bool(
        re.search(
            r"\b(open|opening|openings|obtain|collect|request|require|required|"
            r"need|needs|must|submit)\b",
            q,
        )
    )
    return about_person and about_account and asks_documents and asks_opening


def build_individual_account_document_answer(
    question: str,
    document_id: str,
    chunks: Sequence[Dict],
) -> Optional[Tuple[Dict, List[Evidence]]]:
    """Build a quote-only answer from RBI paragraph 23 and the OVD definition.

    Returns ``None`` when the query is outside this intent or the expected
    source passages are absent, allowing the ordinary retrieval path to run.
    """
    if not matches_individual_account_documents(question, document_id):
        return None

    doc_chunks = [c for c in chunks if c.get("document_id") == document_id]
    intro_marker = (
        "23. For undertaking CDD, the bank shall obtain the following from an individual"
    )
    details_marker = "(2) the proof of possession of Aadhaar number"
    details_end = (
        "financial status of the customer, or the equivalent e-documents thereof."
    )
    ovd_marker = "‘Officially Valid Document (OVD)’ means"
    ovd_end = "containing details of name and address."

    intro_chunk = next((c for c in doc_chunks if intro_marker in _flat(c.get("text", ""))), None)
    details_chunk = next(
        (
            c for c in doc_chunks
            if details_marker in _flat(c.get("text", ""))
            and details_end in _flat(c.get("text", ""))
        ),
        None,
    )
    ovd_chunk = next(
        (
            c for c in doc_chunks
            if ovd_marker in _flat(c.get("text", ""))
            and ovd_end in _flat(c.get("text", ""))
        ),
        None,
    )
    if not (intro_chunk and details_chunk and ovd_chunk):
        return None

    intro_text = _flat(intro_chunk["text"])
    details_text = _flat(details_chunk["text"])
    ovd_text = _flat(ovd_chunk["text"])
    intro_quote = intro_text[intro_text.index(intro_marker):]
    details_start = details_text.index(details_marker)
    details_quote = details_text[details_start:]
    details_quote = details_quote[: details_quote.index(details_end) + len(details_end)]
    ovd_start = ovd_text.index(ovd_marker)
    ovd_quote = ovd_text[ovd_start:]
    ovd_quote = ovd_quote[: ovd_quote.index(ovd_end) + len(ovd_end)]

    evidence = [
        Evidence(chunk=intro_chunk, fused_rank=0, rrf_score=1.0, source_id="S1", flags=["rbi_kyc_clause_route"]),
        Evidence(chunk=details_chunk, fused_rank=1, rrf_score=1.0, source_id="S2", flags=["rbi_kyc_clause_route"]),
        Evidence(chunk=ovd_chunk, fused_rank=2, rrf_score=1.0, source_id="S3", flags=["rbi_kyc_clause_route"]),
    ]
    answer = (
        "RBI KYC Directions paragraph 23 lists the documents for an individual "
        "opening an account:\n\n"
        f"{intro_quote}\n\n{details_quote}\n\n"
        f"{ovd_quote}"
    )
    payload = {
        "status": "answered",
        "answer": answer,
        "important_conditions": [],
        "citations": [
            {"source_id": ev.source_id, "quote": quote}
            for ev, quote in zip(evidence, (intro_quote, details_quote, ovd_quote))
        ],
        "uncertainty_note": (
            "Quoted from paragraph 23 and the OVD definition in the selected "
            "RBI KYC Directions document."
        ),
        "extractive": True,
    }
    return payload, evidence


def matches_identity_document_discrepancy(question: str, document_id: str) -> bool:
    """Recognize RBI KYC questions about inconsistent identity documents."""
    if document_id != "rbi_kyc":
        return False
    q = (question or "").lower()
    asks_discrepancy = bool(
        re.search(r"\b(discrepan\w*|mismatch\w*|inconsisten\w*|conflict\w*)\b", q)
    )
    about_identity_docs = bool(
        re.search(r"\b(identity|identification|kyc|document|documents|customer)\b", q)
    )
    asks_handling = bool(
        re.search(r"\b(handle|handling|resolve|verify|verification|should|must|what|how)\b", q)
    )
    return asks_discrepancy and about_identity_docs and asks_handling


def build_identity_document_discrepancy_answer(
    question: str,
    document_id: str,
    chunks: Sequence[Dict],
) -> Optional[Tuple[Dict, List[Evidence]]]:
    """Answer mismatch questions from the exact RBI KYC identity-check clauses.

    Paragraph 21(3) makes doubt about authenticity or adequacy a trigger for
    customer identification. The Directions define certified-copy checking,
    permit issuer-side document confirmation as a risk-assessment factor, and
    prohibit commencing the relationship without CDD. This route carefully
    distinguishes those stated duties from a bespoke discrepancy workflow,
    which the cited clauses do not prescribe.
    """
    if not matches_identity_document_discrepancy(question, document_id):
        return None

    doc_chunks = [c for c in chunks if c.get("document_id") == document_id]
    specs = [
        (
            "21. The bank shall undertake identification of customers in the following cases:",
            "(3) When there is a doubt about the authenticity or adequacy of the customer identification data it has obtained.",
        ),
        (
            "‘Certified Copy’ – Obtaining the certified copy by the bank shall mean comparing",
            "as per the provisions contained in the Act.",
        ),
        (
            "The bank may also factor in the ability to confirm identity documents through online or other services",
            "offered by issuing authorities, while considering customer’s identity.",
        ),
        (
            "(3) not undertake a transaction or commence an account-based relationship without",
            "following the CDD procedure.",
        ),
    ]
    selected = []
    for start, end in specs:
        found = None
        for chunk in doc_chunks:
            text = _flat(chunk.get("text", ""))
            start_at = text.find(start)
            if start_at < 0:
                continue
            end_at = text.find(end, start_at)
            if end_at < 0:
                continue
            quote = text[start_at : end_at + len(end)]
            evidence_chunk = chunk
            if start.startswith("21."):
                # Paragraph 21 starts under Chapter V on the preceding page;
                # the extractor inherited the prior chapter label here.
                evidence_chunk = dict(chunk)
                evidence_chunk["section"] = (
                    "Chapter V – Customer Identification Procedure (CIP)"
                )
            found = (evidence_chunk, quote)
            break
        if found is None:
            return None
        selected.append(found)

    evidence = [
        Evidence(
            chunk=chunk,
            fused_rank=rank,
            rrf_score=1.0,
            source_id=f"S{rank + 1}",
            flags=["rbi_kyc_identity_discrepancy_route"],
        )
        for rank, (chunk, _) in enumerate(selected)
    ]
    quotes = [quote for _, quote in selected]
    answer = (
        "Under paragraph 21(3), doubt about the authenticity or adequacy of customer identification data "
        "triggers customer identification. For a certified copy, the bank compares the copy with the original; "
        "it may also consider whether the issuing authority offers a way to confirm identity documents. "
        "The bank must complete CDD before starting the account-based relationship. The cited clauses state:\n\n"
        + "\n\n".join(quotes)
    )
    payload = {
        "status": "answered",
        "answer": answer,
        "important_conditions": [],
        "citations": [
            {"source_id": ev.source_id, "quote": quote}
            for ev, quote in zip(evidence, quotes)
        ],
        "uncertainty_note": (
            "This summary is limited to the identity-verification and CDD provisions "
            "in the selected RBI KYC Directions document."
        ),
        "extractive": True,
    }
    return payload, evidence

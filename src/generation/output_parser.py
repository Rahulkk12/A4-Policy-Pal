"""Strict parsing / validation of the model's structured output.

The model never gets to invent page numbers, so the only things validated here
are: the JSON shape, the allowed status values, and that quotes are strings.
Citation *verification* lives in :mod:`src.generation.citation_validator`.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


class OutputError(ValueError):
    """The model returned something that is not a valid answer object."""


class CitationIn(BaseModel):
    source_id: str = Field(min_length=1, max_length=16)
    quote: str = Field(min_length=1, max_length=4000)

    @field_validator("source_id")
    @classmethod
    def _clean_source_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"S\d{1,3}", v):
            raise ValueError(f"source_id must look like S1, S2, ... (got {v!r})")
        return v


class AnswerPayload(BaseModel):
    status: str
    answer: str = ""
    important_conditions: List[str] = Field(default_factory=list)
    citations: List[CitationIn] = Field(default_factory=list)
    uncertainty_note: Optional[str] = None

    @field_validator("status")
    @classmethod
    def _check_status(cls, v: str) -> str:
        v = (v or "").strip().lower()
        aliases = {
            "answered": "answered",
            "answer": "answered",
            "not_found": "not_found",
            "notfound": "not_found",
            "not found": "not_found",
            "refused": "not_found",
            "insufficient": "not_found",
        }
        if v not in aliases:
            raise ValueError(f"status must be 'answered' or 'not_found' (got {v!r})")
        return aliases[v]


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json_object(text: str) -> str:
    fenced = _CODE_FENCE_RE.findall(text)
    candidates = fenced + [text]
    for cand in candidates:
        start = cand.find("{")
        end = cand.rfind("}")
        if start != -1 and end > start:
            return cand[start : end + 1]
    raise OutputError("no JSON object found in model output")


def parse_answer(text: str) -> AnswerPayload:
    """Parse the model output into a validated :class:`AnswerPayload`.

    Raises :class:`OutputError` when the output cannot be trusted; callers then
    fall back to the extractive path rather than guessing.
    """
    if text is None or not str(text).strip():
        raise OutputError("empty model output")
    raw = str(text).strip()
    try:
        obj = json.loads(_extract_json_object(raw))
    except json.JSONDecodeError as exc:
        # A clear "not found" statement is still a usable refusal.
        if re.search(r"\bNOT_FOUND\b", raw) or "not found" in raw.lower()[:200]:
            return AnswerPayload(
                status="not_found",
                answer="Not found in this document.",
                uncertainty_note="Model reported insufficient evidence.",
            )
        raise OutputError(f"model output is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise OutputError("model output is not a JSON object")
    try:
        return AnswerPayload.model_validate(obj)
    except ValidationError as exc:
        raise OutputError(f"answer object failed validation: {exc}") from exc


def parse_safe(text: str) -> Optional[AnswerPayload]:
    try:
        return parse_answer(text)
    except OutputError:
        return None

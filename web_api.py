"""Vercel-compatible, extractive Policy Pal interface."""

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src import config
from src.generation.answer_generator import AnswerGenerator
from src.pipeline import load_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever

app = FastAPI(title="Policy Pal")


@lru_cache(maxsize=1)
def get_generator() -> AnswerGenerator:
    chunks = load_jsonl(config.CHUNKS_PATH)
    return AnswerGenerator(HybridRetriever(bm25=BM25Retriever(chunks)))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    document_id: str = config.ALL_DOCUMENTS


@app.get("/", response_class=HTMLResponse)
def home():
    return Path(__file__).with_name("web_index.html").read_text(encoding="utf-8")


@app.get("/api/documents")
def documents():
    return {
        "documents": [
            {"id": config.ALL_DOCUMENTS, "title": "All documents"},
            *[{"id": d.document_id, "title": d.title} for d in config.DOCUMENTS],
        ]
    }


@app.post("/api/ask")
def ask(request: Question):
    if request.document_id != config.ALL_DOCUMENTS and request.document_id not in config.DOC_BY_ID:
        raise HTTPException(status_code=400, detail="Unknown document")
    result = get_generator().answer(
        request.question, request.document_id, retrieval_mode="bm25", force_extractive=True
    )
    return {
        "status": result.status,
        "answer": result.payload.get("answer", ""),
        "conditions": result.payload.get("important_conditions", []),
        "note": result.payload.get("uncertainty_note"),
        "citations": result.citations,
    }

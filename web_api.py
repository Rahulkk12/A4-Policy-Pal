"""Vercel-compatible, extractive Policy Pal interface."""

from functools import lru_cache
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Policy Pal")

# Keep the homepage available without loading the corpus or retrieval libraries.
PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Policy Pal</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; background: #0c1712; color: #edf5ef; }
    body { margin: 0; }
    main { max-width: 850px; margin: 0 auto; padding: 48px 20px; }
    h1 { font-size: clamp(2rem, 6vw, 3.5rem); margin: 8px 0; letter-spacing: -.04em; }
    .eyebrow { color: #c6f432; font-weight: 700; letter-spacing: .14em; font-size: .8rem; }
    p, small { line-height: 1.6; }
    .muted { color: #a5b8aa; }
    form, article { background: #14231a; border: 1px solid #304337; border-radius: 16px; padding: 20px; margin-top: 24px; }
    label { display: block; margin: 12px 0 8px; font-weight: 600; }
    select, textarea, button { font: inherit; border-radius: 10px; box-sizing: border-box; }
    select, textarea { width: 100%; background: #0c1712; color: inherit; border: 1px solid #49614e; padding: 12px; }
    textarea { min-height: 110px; resize: vertical; }
    button { background: #c6f432; color: #10200c; border: 0; padding: 12px 24px; margin-top: 14px; cursor: pointer; font-weight: 700; }
    button:disabled { opacity: .65; cursor: wait; }
    blockquote { margin: 10px 0; padding-left: 14px; border-left: 3px solid #91ae35; white-space: pre-wrap; }
    .answer { white-space: pre-wrap; }
    [hidden] { display: none; }
  </style>
</head>
<body>
<main>
  <div class="eyebrow">POLICY PAL</div>
  <h1>Ask the regulation.</h1>
  <p class="muted">Search the indexed regulatory documents and review the cited passages. This hosted interface uses keyword retrieval and extractive answers.</p>
  <form id="form">
    <label for="doc">Document</label>
    <select id="doc"><option value="__all__">All documents</option></select>
    <label for="question">Your question</label>
    <textarea id="question" required minlength="3" maxlength="500" placeholder="What documents must a bank obtain when opening an account of an individual?"></textarea>
    <button id="ask" type="submit">Ask</button>
    <p id="progress" class="muted" role="status"></p>
  </form>
  <article id="result" hidden aria-live="polite">
    <h2 id="heading">Answer</h2>
    <div id="answer" class="answer"></div>
    <ul id="conditions"></ul>
    <p id="note" class="muted"></p>
    <section id="sources"></section>
  </article>
</main>
<script>
const byId = id => document.getElementById(id);
fetch('/api/documents').then(r => r.json()).then(data => {
  byId('doc').replaceChildren(...data.documents.map(d => new Option(d.title, d.id)));
}).catch(() => { byId('progress').textContent = 'Could not load the document list.'; });
byId('form').addEventListener('submit', async event => {
  event.preventDefault();
  byId('ask').disabled = true;
  byId('result').hidden = true;
  byId('progress').textContent = 'Searching the documents…';
  try {
    const response = await fetch('/api/ask', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: byId('question').value, document_id: byId('doc').value})
    });
    if (!response.ok) throw new Error('Request failed');
    const data = await response.json();
    byId('heading').textContent = data.status === 'answered' ? 'Answer' : 'No verified answer found';
    byId('answer').textContent = data.answer || 'Try a more specific question or select a document.';
    byId('conditions').replaceChildren(...(data.conditions || []).map(c => {
      const li = document.createElement('li'); li.textContent = c; return li;
    }));
    byId('note').textContent = data.note || '';
    const sources = byId('sources');
    sources.replaceChildren();
    if (data.citations.length) {
      const h = document.createElement('h3'); h.textContent = 'Citations'; sources.append(h);
      for (const c of data.citations) {
        const title = document.createElement('strong');
        title.textContent = c.document_title + ' · page ' + c.page_number;
        const quote = document.createElement('blockquote'); quote.textContent = c.quote;
        sources.append(title, quote);
      }
    }
    byId('result').hidden = false;
    byId('progress').textContent = '';
  } catch (error) {
    byId('progress').textContent = 'The request failed. Please try again.';
  } finally { byId('ask').disabled = false; }
});
</script>
</body>
</html>
"""


@lru_cache(maxsize=1)
def get_generator():
    from src import config
    from src.generation.answer_generator import AnswerGenerator
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever

    with config.CHUNKS_PATH.open(encoding="utf-8") as corpus:
        chunks = [json.loads(line) for line in corpus if line.strip()]
    return AnswerGenerator(HybridRetriever(bm25=BM25Retriever(chunks)))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    document_id: str = "__all__"


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/api/documents")
def documents():
    from src import config

    return {
        "documents": [
            {"id": config.ALL_DOCUMENTS, "title": "All documents"},
            *[{"id": d.document_id, "title": d.title} for d in config.DOCUMENTS],
        ]
    }


@app.post("/api/ask")
def ask(request: Question):
    from src import config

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

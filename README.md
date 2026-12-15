# Policy Pal

An AI question-answering system over **five official Indian financial-regulator
PDFs**. Ask a question about one document; Policy Pal retrieves the relevant
passages, answers using only those passages, cites the page each sentence came
from, and **refuses** when the document does not contain the answer.

Built for the Nexora AI Lab Technical Screening Challenge — Round 1.

---

## Quick start

```bash
python -m pip install -r requirements.txt
python -m scripts.setup_data
streamlit run app.py
```

> If the `streamlit` launcher is not on your `PATH` (common with
> `pip install --user`), use `python -m streamlit run app.py` instead —
> identical behaviour.

`setup_data` downloads the five PDFs, verifies their SHA-256 checksums and page
counts against `data/manifest.json`, extracts text and tables, chunks the
corpus and builds both dense indexes. The processed corpus is also committed,
so the app runs immediately after a clone; re-run setup only if you want to
rebuild from the raw PDFs.

**Optional LLM key** — without one the app uses the extractive fallback (the
mode every README number was measured in). To enable generation, put your key
in either place (both are gitignored):

```bash
copy .env.example .env            # then edit .env → GEMINI_API_KEY=...
```

or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
Shell environment variables (`GEMINI_API_KEY`, `GEMINI_MODEL`, `LLM_PROVIDER`,
`OLLAMA_*`) take precedence over both files, and the local Ollama
alternative needs no key at all.

**Tests**

```bash
python -m pytest tests -q        # 96 passed
```

---

## What is in the box

| Screen | What it does |
|---|---|
| **Ask Policy Pal** | Question answering with verified page citations, evidence list and live evidence-gate diagnostics |
| **Document Explorer** | Provenance per PDF: official URL, SHA-256, page count, version, detected outline, extracted tables, chunk browser |
| **Evaluation Dashboard** | Measured comparison of the three systems, accuracy by question type, per-question drill-down |
| **Model Card & Limitations** | Intended use, method, measured results and an honest *What failed* list |

The sidebar selects both the **document** and the **retrieval system**
(hybrid / BM25-only / dense-only), so the baselines can be compared live on the
same question.

---

## Source documents

All five are the regulator's own publications, downloaded from official URLs and
frozen in `data/manifest.json`.

| ID | Document | Pages | Tables | SHA-256 (first 16) |
|---|---|---:|---:|---|
| `rbi_kyc` | RBI (Commercial Banks – Know Your Customer) Directions, 2025 | 103 | 2 | `46497f592533f837` |
| `rbi_rbc` | RBI (Commercial Banks – Responsible Business Conduct) Directions, 2025 | 161 | 35 | `7352c4e121852157` |
| `rbi_cards` | RBI (Commercial Banks – Credit/Debit Cards) Directions, 2025 | 34 | 1 | `912d4cafbc1c616d` |
| `sebi_ia` | SEBI Master Circular for Investment Advisers (6 Feb 2026) | 99 | 21 | `ab1d6f24e184cc27` |
| `sebi_lodr` | SEBI LODR Master Circular (30 Jan 2026) | 291 | 143 | `fa3b4360d2a86be6` |

**Totals:** 688 pages · 12,153 text blocks · 202 tables · 2,030 structure-aware
chunks · 1,502 baseline chunks. All pages were text-native; no OCR was needed.

---

## How it works

```
PDF ──► PyMuPDF page text + find_tables ──► header/footer & TOC cleaning
     ──► section detection ──► structure-aware chunking (tables kept whole)
     ──► per-document BM25 index + all-MiniLM-L6-v2 embeddings
                                                          │
question ──► document-scoped retrieval ──► RRF fusion ──► evidence gate
         ──► LLM generation  (or extractive fallback)
         ──► strict output parse ──► citation verification ──► answer | refusal
```

- **Ingestion** — PyMuPDF `find_tables` with continuation rows merged across
  page breaks; headers/footers stripped; TOC lines detected by dot leaders and
  excluded from chunking so a table of contents never becomes an "answer".
- **Chunking** — the final system chunks by detected section and keeps table
  rows whole. Both baselines use fixed-size 200-token chunks with 35-token
  overlap, so the comparison isolates *retrieval + chunking*, not generation.
- **Retrieval** — per-document BM25 (`rank-bm25`) and
  `sentence-transformers/all-MiniLM-L6-v2` cosine, fused with Reciprocal Rank
  Fusion (k=60). Per-document indexes make isolation **structural**: chunks from
  another PDF can never enter the candidate set.
- **Evidence gate** — a passage must clear lexical, semantic and
  IDF-weighted term-coverage thresholds (`src/config.py::EVIDENCE_GATE`) before
  generation runs. Thresholds were tuned on the **development set only**.
- **Generation** — with an LLM key (`GEMINI_API_KEY` or a local Ollama), a fixed
  versioned prompt and structured output. **Without a key** — the configuration
  actually used for every number in this README — an extractive path quotes
  verbatim sentences and never paraphrases. Both paths share the same prompts,
  the same citation policy and the same verifier.
- **Citation verification** — the model only ever sees `S1…S8` labels. Page
  numbers, document titles and versions are attached afterwards from chunk
  metadata, and a quote is accepted only if it occurs in the chunk its label
  points at. An answer whose citations all fail verification is downgraded to
  a refusal rather than shown unverified.

---

## Evaluation

### Datasets

| File | Size | Composition | Purpose |
|---|---:|---|---|
| `data/gold_questions.jsonl` | 44 | 20 text · 12 table · 7 unanswerable · 5 exception | Final reported measurement |
| `data/dev_questions.jsonl` | 12 | 4 text · 4 table · 2 unanswerable · 2 exception | Threshold tuning only |
| `data/holdout_questions.jsonl` | 23 | 8 text · 9 table · 3 unanswerable · 3 exception | Unbiased check, authored **before** any fix work |

Every question carries verified `expected_pages`, `answer_keywords` and a
rationale, written from manual page-by-page reads of the PDFs. The three sets do
not overlap.

**Holdout protocol.** The holdout was authored and committed first
(`7f608cb`), then every retrieval/generation fix was developed against the dev
and gold sets only; the holdout was evaluated once at the end and is
**report-only** — its failures were not iterated on. This makes it the honest
measure of generalisation; see the pre/post table below.

### Results (measured, 44-question gold set)

Produced by `python -m src.evaluation.run_evaluation`. All three systems share
the same evidence gate, the same prompts and the same citation verifier.

| Metric | BM25 only | Dense only | **Hybrid RRF** |
|---|---:|---:|---:|
| Hit@3 | 0.750 | 0.656 | **0.812** |
| Hit@5 | 0.812 | 0.719 | **0.938** |
| MRR | 0.676 | 0.604 | **0.694** |
| Overall accuracy | 0.750 | 0.682 | **1.000** |
| Answerable accuracy | 0.656 | 0.562 | **1.000** |
| Correct refusal rate | 1.000 | 1.000 | 1.000 |
| False refusal rate ↓ | **0.094** | 0.250 | 0.000 |
| Citation accuracy | 0.339 | 0.347 | **0.458** |
| Citation coverage | 0.655 | 0.708 | **0.844** |

**Accuracy by question type**

| Type (n) | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| text (20) | 0.950 | 0.800 | **1.000** |
| table (12) | 0.167 | 0.167 | **1.000** |
| unanswerable (7) | 1.000 | 1.000 | 1.000 |
| exception (5) | 1.000 | 1.000 | 1.000 |

> **Read the gold number with care.** The gold set was used to diagnose and
> verify each fix during development, so 1.000 is an *in-sample* figure and is
> almost certainly optimistic. The held-out set below is the honest estimate.

### Held-out results (23 questions, evaluated once after all fixes)

| Metric | BM25 only | Dense only | **Hybrid RRF** | Hybrid *before* fixes |
|---|---:|---:|---:|---:|
| Hit@3 | 0.529 | 0.412 | **0.824** | 0.765 |
| Hit@5 | 0.529 | 0.471 | 0.824 | **0.882** |
| Overall accuracy | 0.522 | 0.478 | **0.739** | 0.478 |
| Answerable accuracy | 0.353 | 0.294 | **0.647** | 0.294 |
| False refusal rate ↓ | 0.294 | 0.471 | **0.118** | 0.235 |
| Citation accuracy | 0.139 | 0.204 | 0.456 | 0.462 |

The fix round moved held-out accuracy **0.478 → 0.739** and answerable accuracy
**0.294 → 0.647** while halving false refusals — real generalisation, but far
from the in-sample gold figure. The 6 remaining held-out failures (2 gate
refusals where retrieval already found the answer, 4 table cell-selection
misses) are left unfixed on purpose: tuning against them would convert the
holdout into a second dev set.

Reading the tables honestly:

- **Hybrid leads on every accuracy metric on both sets.** The one metric it
  does not win is holdout Hit@5 (0.824 vs 0.882 before the fixes) — the
  grounding and definitional changes reorder candidates slightly.
- **The table-aware story is the clearest result:** 1.000 vs 0.167 for both
  baselines on gold, 0.556 vs 0.000 on the holdout, where baselines use
  fixed-size chunks that split tables apart.
- **Dense-only over-refuses** (holdout false refusal 0.471): it retrieves
  paraphrases that score well semantically but lack the exact terms the
  citation verifier and the IDF gate need. That is a real property of the
  system, not a bug we hid.
- **Citation accuracy is the strictest number** — it scores *each* emitted
  citation against the gold page set, so a correct answer that also quotes a
  neighbouring page is partially penalised. `citation coverage` (at least one
  correct citation) is the companion figure.

Regenerate everything with:

```bash
python -m src.evaluation.run_evaluation                              # gold
python -m src.evaluation.run_evaluation --questions data/dev_questions.jsonl --out artifacts/results_dev
python -m src.evaluation.run_evaluation --questions data/holdout_questions.jsonl --out artifacts/results_holdout
```

---

## Project layout

```
app.py                      Ask Policy Pal
pages/                      Document Explorer · Evaluation Dashboard · Model Card
src/
  config.py                 paths, document specs, evidence-gate thresholds
  pipeline.py               variant wiring (hybrid / bm25 / dense)
  ingestion/                downloader, validator, extractor, tables, sections, chunking
  retrieval/                tokenizer, BM25, dense, RRF, hybrid + gate
  generation/               prompts, providers, parser, selector, citations, refusal
  evaluation/               metrics, scoring, runner, reporting
  ui.py                     shared Streamlit rendering
scripts/                    setup_data, build_corpus, build_index, validate_corpus
tests/                      96 tests incl. end-to-end AppTest of every screen
data/                       manifest, gold/dev/holdout sets, processed corpus (raw PDFs ignored)
artifacts/results/          evaluation output consumed by the dashboard
artifacts/results_dev/      dev-set run · artifacts/results_holdout/ held-out run
artifacts/results_holdout_pre/  held-out run captured before the fix round
```

---

## What failed / limitations

1. **Held-out accuracy is 0.739, not the gold set's 1.000.** The gold set was
   used for diagnosis during development, so its perfect score is in-sample.
   The six held-out failures are: 2 questions where retrieval finds the right
   page but the IDF gate refuses (the threshold cannot be lowered without
   losing unanswerable refusals on dev), and 4 table questions answered with a
   header/lead-in row instead of the specific cell. Left unfixed on purpose —
   iterating on them would make the holdout a dev set.
2. **Refusal is imperfect in both directions.** Hybrid still answers some
   questions the document does not contain (a GST-rate question passes the gate
   because several of its terms are genuinely rare in that document), and it
   refuses some answerable questions whose wording differs enough from the
   document to drop IDF coverage below threshold (holdout false-refusal rate
   0.118).
3. **Scenario-style tables are still the weak spot.** Multi-column
   illustrations are often answered with the table's header or lead-in paragraph
   instead of the specific cell — 4 of the 6 held-out failures are this class.
4. **Citation accuracy is low in absolute terms (0.458 gold / 0.456 holdout)**
   because multi-sentence extractive answers quote several pages while gold
   records usually name one. This is reported, not smoothed over.
5. **The evidence gate is shared and includes a lexical check**, which is
   required for verifiable citations but structurally disadvantages the
   dense-only baseline. Disclosed rather than presented as a neutral result.
6. **Extractive answers are not fluent summaries.** With no LLM key the answer
   is a short list of verbatim sentences — no hallucination, less readability.
   Every number in this README was produced in that mode.
7. **Not done, and not claimed:** no cloud deployment, no human-expert review,
   no red-team or adversarial testing beyond the five injection-style gold
   questions, no GPU.
8. **Single-session Git history.** All commits were made in one working session
   on 15 Dec 2026, so the dates do not span the three days the challenge
   describes. Nothing was backdated.

See the **Model Card & Limitations** page in the app for the same content, and
[`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) for how AI tools were used.

---

## License

MIT — see [`LICENSE`](LICENSE).

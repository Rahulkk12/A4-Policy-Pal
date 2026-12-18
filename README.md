# Policy Pal

An AI question-answering system over **18 searchable Indian laws and
regulatory PDFs**. Ask a question about one document; Policy Pal retrieves the
relevant passages, answers using only those passages, cites the page each
sentence came from, and **refuses** when the document does not contain the
answer.

Built for the Nexora AI Lab Technical Screening Challenge — Round 1.

---

## Deploy on Vercel

Import this repository into Vercel with the project root set to the repository
root. Leave the framework preset on automatic detection and redeploy the
commit containing `pyproject.toml` and `web_api.py`. The configured entry point
is `web_api:app`.

The Vercel interface searches the committed corpus using BM25 and returns
extractive answers with source and page citations. The full Streamlit
interface, including hybrid retrieval and evaluation pages, remains available
locally or on a host that supports a persistent Streamlit server.

To run the Vercel interface locally, install `requirements.txt` and run
`python -m uvicorn web_api:app --reload`.

## Quick start

```bash
python -m pip install -r requirements-streamlit.txt
python -m scripts.setup_data
streamlit run app.py
```

> If the `streamlit` launcher is not on your `PATH` (common with
> `pip install --user`), use `python -m streamlit run app.py` instead —
> identical behaviour.

The processed corpus and both dense indexes are committed, so the app runs
immediately after a clone. `python -m scripts.setup_data` downloads and
verifies the five sources with official URLs, then expects the 13 additional
locally supplied PDFs in `data/raw/` under the filenames listed below. Raw PDFs
are gitignored. If any are missing, setup stops with an explicit error rather
than silently creating an incomplete index.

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
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

---

## What is in the box

| Screen | What it does |
|---|---|
| **Ask Policy Pal** | Question answering with verified page citations, downloadable highlighted source pages, evidence list and live evidence-gate diagnostics |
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

**Totals:** 688 pages · 11,490 text blocks · 202 tables · 2,039 structure-aware
chunks · 1,504 baseline chunks. All pages were text-native; no OCR was needed.

The following 13 additional PDFs were supplied locally and are indexed as
separate documents. Titles and metadata were read from the PDFs; the original
download URLs were not supplied, so their provenance and currentness are not
independently verified. The manifest marks these entries
`uploaded-local-unverified`.

| Document ID | PDF title | Pages |
|---|---|---:|
| `cgst_act_2017` | Central Goods and Services Tax Act, 2017 | 103 |
| `cgst_rules_2017_part_a` | Central Goods and Services Tax Rules, 2017 - Part A (Rules) | 167 |
| `cgst_rules_2017_part_b` | Central Goods and Services Tax Rules, 2017 - Part B (Forms) | 453 |
| `code_on_social_security_2020` | Code on Social Security, 2020 | 113 |
| `companies_incorporation_rules_2014` | Companies (Incorporation) Rules, 2014 | 109 |
| `passports_act_1967` | Passports Act, 1967 | 13 |
| `sebi_master_circular_mutual_funds_2026` | SEBI Master Circular for Mutual Funds (20 Mar 2026) | 748 |
| `sebi_master_circular_stock_brokers_2025` | SEBI Master Circular for Stock Brokers (17 Jun 2025) | 400 |
| `sebi_mutual_fund_regulations_1996` | SEBI (Mutual Funds) Regulations, 1996 | 162 |
| `sebi_stock_broker_client_rights_obligations` | Rights and Obligations of Stock Brokers, Sub-Brokers and Clients | 6 |
| `sebi_stock_brokers_regulations_1992` | SEBI (Stock-Brokers) Regulations, 1992 | 55 |
| `sebi_stock_brokers_sub_brokers_regulations_1992` | SEBI (Stock-Brokers and Sub-Brokers) Regulations, 1992 | 45 |
| `sebi_stock_brokers_regulations_2026` | SEBI (Stock Broker) Regulations, 2026 | 50 |

`sebi_regulations_compilation_scanned_ocr_required.pdf` is an image-only
three-page file and is excluded from the searchable corpus because OCR is not
configured. It must not be treated as an indexed source. The earlier evaluation
sets cover the original five PDFs only; no accuracy claim below applies to the
13 added PDFs until a separate gold set is authored and evaluated for them.

---

## How it works

```
PDF ──► PyMuPDF page text + find_tables ──► header/footer & TOC cleaning
     ──► section detection ──► structure-aware chunking (tables kept whole)
     ──► BM25 indexes + all-MiniLM-L6-v2 embeddings
                                                          │
question ──► selected or all-document retrieval ──► RRF fusion ──► reranking ──► evidence gate
         ──► LLM generation  (or extractive fallback)
         ──► strict output parse ──► citation and claim checks ──► answer | refusal
```

- **Ingestion** — PyMuPDF `find_tables` with continuation rows merged across
  page breaks; headers/footers stripped; TOC lines detected by dot leaders and
  excluded from chunking so a table of contents never becomes an "answer";
  printed page furniture (`Page 13 of 291` footers and bare page-number lines)
  dropped before chunking so a page label can never be stitched into an
  answer's text.
- **Chunking** — the final system chunks by detected section and keeps table
  rows whole. Both baselines use fixed-size 200-token chunks with 35-token
  overlap. The `scripts.compare_chunking` experiment uses the same BM25
  retriever and page-aware scoring for both strategies, isolating chunking
  rather than changing the retriever and chunker at once.
- **Retrieval** — BM25 (`rank-bm25`) and
  `sentence-transformers/all-MiniLM-L6-v2` cosine, fused with Reciprocal Rank
  Fusion (k=60). Choose **All documents** in the sidebar to search the entire
  indexed collection. Selecting a specific PDF restricts retrieval to that PDF.
  Citations identify the source PDF and page. Hybrid retrieval considers
  48 candidates per retriever and reranks them using query term coverage,
  proximity, headings and the original fusion rank. The top 12 passages are
  passed onward. Up to two following chunks can be included when a passage ends
  mid-clause. A failed gate can retry once with a recognized regulatory phrase
  rewritten. The diagnostics identify a successful retry.
- **Evidence gate** — a passage must clear lexical, semantic and
  IDF-weighted term-coverage thresholds (`src/config.py::EVIDENCE_GATE`) before
  generation runs. Thresholds were tuned on the **development set only**.
- **Generation** — with an LLM key (`GEMINI_API_KEY` or a local Ollama), a fixed
  versioned prompt and structured output; transient provider errors (429/5xx)
  are retried with backoff instead of silently dropping to the fallback path.
  **Without a key** — the configuration
  actually used for every number in this README — an extractive path quotes
  verbatim sentences and never paraphrases. Both paths share the same prompts,
  the same citation policy and the same verifier.
- **Citation verification** — the model only ever sees `S1…S8` labels. Page
  numbers, document titles and versions are attached afterwards: a quote is
  accepted only if it occurs in the chunk its label points at, and its page
  is resolved to the source block the sentence actually sits on. Chunks are
  labelled with the page they *start* on and often continue onto the next
  one, so crediting the label directly cited continuation-page answers one
  page too early (`src/utils/page_map.py` fixes this for both citations and
  Hit@k). An answer whose citations all fail verification is downgraded to
  a refusal rather than shown unverified.
- **Claim checks** — generated sentences and conditions are compared with verified
  quotations for term coverage, numbers, negation and modal words. If a claim
  cannot be matched, the app shows source excerpts. This lexical check can miss
  changes in meaning and does not establish legal entailment.
- **Source highlighting** — a citation can generate a one-page PDF with the
  matched passage highlighted. On a local run the source PDF is read from
  `data/raw/`; on a hosted deployment, upload the selected PDF when prompted.
  The uploaded file is used only for that session and the quote must still be
  found on the cited physical page.
- **Answer-level subject validation** — a fully cited answer can still answer
  the wrong subject (the reproduced failure quoted SHG and FPI exemptions for
  a question about an *individual's* savings account). Before an answer is
  returned, its entities are checked against the question's; a conflict
  (`src/generation/answerability.py`) refuses with `entity_mismatch` instead
  of displaying it. Refusal reasons are recorded so the evaluation can tell
  "not in this document" from "retrieval missed it".

---

## Evaluation

### Retrieval improvements

The Evaluation Dashboard shows the recorded hybrid results alongside the earlier
results. These runs use forced extractive generation, so they measure retrieval
and citation outcomes without measuring the generated-claim fallback. On the
12-question development set, Hit@5 rose from 0.875 to 1.000 and MRR from 0.891
to 0.906. On the 44-question gold set, Hit@5 rose from 0.906 to 0.969 while
overall accuracy stayed at 0.977. Citation coverage fell from 0.969 to 0.938.
The holdout and adversarial aggregate metrics were unchanged. The small sets
limit conclusions about performance on other documents.

The results are stored under `artifacts/results_retrieval_*`. To reproduce one
split, run `python -m src.evaluation.run_evaluation --variant hybrid --questions
data/dev_questions.jsonl --out artifacts/results_retrieval_dev`. Replace `dev`
with the desired split in both paths. The earlier comparison below remains
available for comparison.

### Datasets

| File | Size | Composition | Purpose |
|---|---:|---|---|
| `data/gold_questions.jsonl` | 44 | 20 text · 12 table · 7 unanswerable · 5 exception | Final reported measurement |
| `data/dev_questions.jsonl` | 12 | 4 text · 4 table · 2 unanswerable · 2 exception | Threshold tuning only |
| `data/holdout_questions.jsonl` | 23 | 8 text · 9 table · 3 unanswerable · 3 exception | Unbiased check, authored **before** any fix work |
| `data/adversarial_questions.jsonl` | 12 | 7 text · 1 table · 4 unanswerable | Challenge set (entity confusion + cross-document lures), report-only |

Every question carries verified `expected_pages`, `answer_keywords` and a
rationale, written from manual page-by-page reads of the PDFs. The four sets do
not overlap.

**Holdout protocol.** The holdout was authored and committed first
(`7f608cb`), then every retrieval/generation fix was developed against the dev
and gold sets only; the holdout was evaluated at the end and is **report-only**
— its failures were not iterated on. It has been re-run since only to
re-measure with the corrected page-aware scorer (a instrumentation fix applied
uniformly to all three sets, not a change tuned on holdout output); the same
six failures remain. This makes it the honest measure of generalisation; see
the pre/post table below.

**Adversarial protocol.** The 12-question challenge set was authored from the
one failure this system actually reproduced (the savings-account question that
answered with SHG/FPI content), plus entity-confusion controls and four
cross-document lures, each keyword group verified page-by-page in the PDFs.
It is **report-only**: no threshold, prompt or component was changed in
response to its results, so it keeps measuring what it was built to measure.

### Results (measured, 44-question gold set)

Produced by `python -m src.evaluation.run_evaluation` in **forced-extractive**
mode (the runner never calls an LLM unless explicitly passed `--llm`, so the
figures cannot silently depend on the network, quota or a model update —
pinned by `tests/test_eval_mode.py`). All three systems share the same evidence
gate, the same prompts and the same citation verifier.

> **Metric note.** Hit@3/Hit@5, MRR and the citation metrics are *page-aware*:
> a retrieved chunk counts toward a gold page when any text it contains sits on
> that page (chunks routinely start on one page and continue onto the next),
> and each quote is credited to the page of the sentence it actually comes from
> (`src/utils/page_map.py`). An earlier start-page-only scorer understated both
> retrieval and citations; every number below was regenerated with the final
> scorer, and `python -m scripts.verify_release` re-derives each printed figure
> from the committed artifacts.

| Metric | BM25 only | Dense only | **Hybrid RRF** |
|---|---:|---:|---:|
| Hit@3 | **0.906** | 0.812 | **0.906** |
| Hit@5 | **0.938** | 0.812 | 0.906 |
| MRR | **0.918** | 0.771 | 0.851 |
| Overall accuracy | 0.750 | 0.682 | **1.000** |
| Answerable accuracy | 0.656 | 0.562 | **1.000** |
| Correct refusal rate | 1.000 | 1.000 | 1.000 |
| False refusal rate ↓ | 0.094 | 0.250 | **0.000** |
| Citation accuracy | 0.460 | 0.493 | **0.542** |
| Citation coverage | 0.862 | 0.875 | **0.969** |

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

### Held-out results (23 questions, evaluated after all fixes)

| Metric | BM25 only | Dense only | **Hybrid RRF** | Hybrid *before* fixes |
|---|---:|---:|---:|---:|
| Hit@3 | 0.647 | 0.529 | **1.000** | 0.765† |
| Hit@5 | 0.706 | 0.588 | **1.000** | 0.882† |
| Overall accuracy | 0.522 | 0.522 | **0.739** | 0.478 |
| Answerable accuracy | 0.353 | 0.353 | **0.647** | 0.294 |
| False refusal rate ↓ | 0.294 | 0.471 | **0.118** | 0.235 |
| Citation accuracy | 0.264 | 0.370 | **0.489** | 0.462† |

† The *before fixes* column is the historical pre-fix run and was scored with
the old start-page-only metric; the post-fix columns use the page-aware metric
described above. Accuracy and refusal rows are scorer-independent and directly
comparable across the two columns — that is where the fix round moved
0.478 → 0.739. The Hit@k and citation rows are **not** strictly comparable
across columns (the pre-fix run's raw evidence was not stored, so it cannot be
rescored); they are shown for reference, not as a like-for-like delta.

The fix round moved held-out accuracy **0.478 → 0.739** and answerable accuracy
**0.294 → 0.647** while halving false refusals — real generalisation, but far
from the in-sample gold figure. The 6 remaining held-out failures (2 gate
refusals where retrieval already found the answer, 4 table cell-selection
misses) are left unfixed on purpose: tuning against them would convert the
holdout into a second dev set.

Reading the tables honestly:

- **Hybrid leads on every accuracy metric on both sets**, and on every
  holdout retrieval metric (Hit@3 and Hit@5 1.000, MRR 0.931). On gold the
  rank metrics are tighter: BM25 edges it on Hit@5 (0.938 vs 0.906) and MRR
  (0.918 vs 0.851). Those are rank-order numbers only — re-packing the corpus
  to strip printed page furniture moved a few chunk boundaries, which pushed
  one answerable question out of hybrid's Hit@5 window and improved BM25's
  first-relevant ranks; accuracy did not move (gold 1.000, holdout 0.739) and
  hybrid keeps the decisive advantage on table questions (gold 1.000 vs 0.167).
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

### Adversarial results (12 questions, report-only)

| Metric | BM25 only | Dense only | **Hybrid RRF** |
|---|---:|---:|---:|
| Overall accuracy | 0.583 | 0.750 | **0.750** |
| Answerable accuracy | 0.500 | 0.625 | **0.625** |
| Correct refusal rate | 0.750 | 1.000 | **1.000** |
| False refusal rate ↓ | 0.375 | 0.250 | **0.250** |
| Citation accuracy | 0.600 | 0.583 | **0.667** |

The hybrid system refuses all four cross-document / off-topic lures (BM25
answers one of them — a lexical match cannot tell "asked of the wrong
document" from "wording overlap"), and its three remaining failures are
reported here with root causes rather than tuned away:

1. **adv_001 — the reproduced failure, contained but not solved.** Retrieval
   still misses the OVD-definition page (page 8 never enters the 12
   candidates), yet every question term matches *other* passages, so the
   evidence gate passes and the extractive selector would have returned the
   original wrong answer — SHG/FPI exemptions for an *individual's* account.
   The answer-level entity check now catches exactly that (question entity
   `individual` vs answer entities `fpi, shg`) and refuses with
   `entity_mismatch` instead of displaying it. Closing the recall gap itself
   would require the definitions-section RRF boost, which was implemented,
   swept on dev (`scripts/tune_definitional_boost`, candidates
   1.0/1.5/2.0/3.0) and **rejected**: no candidate produced a keyword-matched
   answer for this question and dev MRR degraded (0.679 → 0.615–0.500), so it
   ships at 1.0 (disabled) rather than as a net-harmful knob.
2. **adv_002 — answered correctly but incompletely.** The extractive selector
   quoted the SHG "no CDD of all members" sentence and omitted the
   "office bearers" sentence from the same paragraph, so one keyword group
   missed. The substance is right; the selector's sentence budget is the
   constraint.
3. **adv_008 — gate false refusal on a comparison question.** All three
   subject pages were retrieved (38 and 49 in the top two candidates, 39 at
   rank five), but the grounding check requires every content token to occur
   verbatim in the corpus and the token `differ` does not (the corpus has
   `different` ×44, `differences`, `differential` — never `differ` alone), so
   the gate returned `term_outside_corpus`. Root-caused and **left unfixed on
   purpose**: this set is report-only, and loosening the gate because a
   challenge question failed would turn it into a second dev set. The failure
   mode is a safe refusal, not a fabricated answer.

Regenerate everything with:

```bash
python -m src.evaluation.run_evaluation                              # gold
python -m src.evaluation.run_evaluation --questions data/dev_questions.jsonl --out artifacts/results_dev
python -m src.evaluation.run_evaluation --questions data/holdout_questions.jsonl --out artifacts/results_holdout
python -m src.evaluation.run_evaluation --questions data/adversarial_questions.jsonl --out artifacts/results_adversarial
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
  utils/                    true per-page attribution for chunks (page_map)
  ui.py                     shared Streamlit rendering
scripts/                    setup_data, build_corpus, build_index, validate_corpus,
                            verify_release (real-data audit)
tests/                      151 tests incl. end-to-end AppTest of every screen
data/                       manifest, gold/dev/holdout/adversarial sets, processed corpus (raw PDFs ignored)
artifacts/results/          evaluation output consumed by the dashboard
artifacts/results_dev/      dev-set run · artifacts/results_holdout/ held-out run
artifacts/results_adversarial/  adversarial challenge-set run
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
4. **Citation accuracy is low in absolute terms (0.542 gold / 0.489 holdout)**
   because multi-sentence extractive answers quote several pages while gold
   records usually name one. This is reported, not smoothed over.
5. **The evidence gate is shared and includes a lexical check**, which is
   required for verifiable citations but structurally disadvantages the
   dense-only baseline. Disclosed rather than presented as a neutral result.
6. **Extractive answers are not fluent summaries.** The answer is a short
   list of verbatim sentences — no hallucination, less readability. Every
   number in this README was produced in that mode; the runner forces it even
   when an LLM key is configured (see `--llm` for an explicit, separately
   labelled LLM run whose results are never reported here).
7. **16% of chunks are longer than the dense encoder's window.** 328 of
   2,039 chunks exceed all-MiniLM-L6-v2's 256-token limit (the worst is 966
   tokens), so their dense vectors cover only the opening of the chunk —
   setup_data prints a truncation warning for exactly this reason. BM25 still
   indexes the full text and RRF combines both retrievers, which is why Hit@k
   stays high, but the dense signal for those chunks is partial. Re-chunking
   after the holdout had been seen would invalidate the frozen evaluation, so
   the system was left as measured and the limitation is reported here.
8. **Not done, and not claimed:** no cloud deployment, no human-expert review,
   no GPU. Adversarial coverage is the 12-question challenge set described
   above — a targeted probe, not a red-team exercise; its three remaining
   hybrid failures are reported, not tuned away.
9. **Single-session Git history.** All commits were made in one working session
   on 15 Dec 2026, so the dates do not span the three days the challenge
   describes. Nothing was backdated.

See the **Model Card & Limitations** page in the app for the same content, and
[`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) for how AI tools were used.

---

## License

MIT — see [`LICENSE`](LICENSE).

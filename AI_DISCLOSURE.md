# AI Use Disclosure

This project was produced with substantial AI assistance. This file states
plainly what the AI did, what it did not do, and where that should change how
you read the results.

## Tools

- **AI coding agent** — an LLM agent working in an agentic coding harness
  (OpenCode, model `mimo-v2.6-flash-free`) wrote essentially all code, tests
  and documentation in this repository, and ran the commands that produced the
  data and the numbers.
- **Open-source libraries, not AI services** — the shipped system uses PyMuPDF,
  rank-bm25, sentence-transformers (`all-MiniLM-L6-v2`), NumPy, Streamlit and
  Plotly. No paid API is required to run it.
- **No LLM was used for the reported answers.** Every metric in the README was
  produced with the *extractive* generation path. No LLM API key existed in
  the environment when the measurements were first taken; a Gemini key was
  added later and the LLM path was smoke-tested on two gold questions (both
  keyword-correct, `provider=gemini`, `mode=llm`, ~101s per answer) — a
  functionality check, **not** an evaluation. Because a key now exists and
  would otherwise be picked up silently, `src/evaluation/run_evaluation.py`
  **forces** the extractive path (regression-tested in
  `tests/test_eval_mode.py`): re-running the evaluation can never drift onto
  the network, quota or a model update. The LLM path shares the same prompts
  and citation verifier, but its quality was **not measured**, and no metric
  in the README comes from it.

## What the AI did

- Downloaded and verified the five official-source PDFs; recorded their
  SHA-256 checksums, page counts and official URLs in `data/manifest.json`.
- Indexed 13 additional PDFs supplied locally. Their original source URLs and
  current-version status were not independently verified. The scanned SEBI
  compilation is excluded because OCR is not configured.
- Wrote the ingestion pipeline (text extraction, `find_tables` extraction with
  continuation-row merging, header/TOC detection, section detection, chunking),
  the retrieval stack, the generation and citation-verification stack, the
  evaluation harness, the Streamlit app and the test suite.
- **Authored all three question datasets.** The 44 gold and 12 development
  questions were written by the agent by reading the PDFs page by page through
  its own extraction scripts, and each answer's `expected_pages` was checked
  against the actual page text at authoring time. A 23-question **held-out**
  set was authored and committed first (commit `7f608cb`), before any of the
  fix work, so it could serve as an unbiased check afterwards.
- Diagnosed failures by inspecting real outputs, then fixed mechanisms (a
  sentence splitter that shattered PDF line-wraps, a selector that preferred
  section intros, a gate that could not detect "not in this document") and
  re-ran the evaluation.
- Evaluated the held-out set after all fixes were in, and reported the result
  in the README next to the pre-fix baseline — without iterating on its
  failures. It was re-run later only to re-measure with a corrected
  page-aware scorer (a scoring bug found during a release audit: quotes were
  credited to a chunk's *start* page even when the sentence sat on the next
  page; the fix is mechanism-level and applied uniformly to gold, dev and
  holdout alike, and no threshold or behaviour was tuned on holdout output).
- Produced every number in the README by running
  `python -m src.evaluation.run_evaluation`. **No metric was typed by hand.**

## What the AI did not do

- **No human review of any kind.** No domain expert checked the gold answers,
  no second person reviewed the code, and no one proof-read this disclosure
  before you read it.
- **No deployment.** The app was run and tested locally only. There is no
  hosted instance.
- **No independent verification of the source documents.** Checksums and page
  counts were verified against the files as downloaded from the regulators'
  sites, not against a second independent copy.
- **No adversarial testing** beyond the five injection-style questions in the
  gold set.
- **No fine-tuning.** The embedding model is used exactly as released.

## How this should affect your reading of the results

1. **The benchmark is AI-authored.** A model writing the test set for the model
   being tested can share blind spots: questions may be phrased the way the
   system already likes to be asked, and the expected answers reflect the
   agent's reading of the document rather than an independent expert's. The
   page-level grounding makes accidental fabrication unlikely, but it is not a
   substitute for human annotation. Treat the numbers as a self-consistent
   measurement, not as an external benchmark score.
2. **The gold set was seen during development.** Thresholds in
   `src/config.py::EVIDENCE_GATE` were selected on the 12-question *development*
   set only, and the README says so — but the agent also ran the gold set
   mid-project, read the failures, and fixed the mechanisms behind them. That is
   weaker than a strictly held-out protocol. The 1.000 gold accuracy is an
   in-sample figure. The held-out set (committed before the fixes, evaluated
   once at the end, 0.739 accuracy) is the honest generalisation estimate —
   and even it was authored by the same AI, so caveat 1 still applies.
3. **The test suite proves the code behaves as written, not that it is
   correct.** Tests include document-isolation checks and source-grounded
   answer regressions. They were written by the same AI that wrote the
   implementation.
4. **Commit history is single-session.** Everything was committed on
   15 Dec 2026 in one session. Nothing was backdated to look like multi-day work.

## Reproduce it yourself

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.setup_data
python -m pytest tests -q
python -m src.evaluation.run_evaluation
python -m src.evaluation.run_evaluation --questions data/holdout_questions.jsonl --out artifacts/results_holdout
python -m scripts.verify_release     # checksums, grounding, README-vs-artifacts
streamlit run app.py
```

If you re-run the evaluation you will regenerate the exact figures quoted in
the README from `artifacts/results/gold_questions_summary.json` and
`artifacts/results_holdout/holdout_questions_summary.json`. If the raw PDFs
are present, `scripts/verify_release.py` additionally re-checks their SHA-256
checksums against `data/manifest.json` and verifies that every gold/dev/holdout
answer keyword really occurs on the pages the record claims.

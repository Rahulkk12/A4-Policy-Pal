"""Release audit: prove that every claim in this project rests on real data.

Run with::

    python -m scripts.verify_release

This is an *evidence* check, not a test of the model.  It re-derives, from
the files on disk, everything the README asserts:

A. **PDF authenticity** — recompute SHA-256 and page count of the five raw
   PDFs and compare with ``data/manifest.json`` (size included).
B. **Extraction counts** — block/table/chunk counts actually present in
   ``data/processed`` versus the counts recorded in the manifest, so the
   committed corpus provably came from those exact PDFs.
C. **Chunk provenance** — a sample of structured chunks must be textually
   present in the blocks they claim to come from (chunks are derived, not
   invented).
D. **Question grounding** — for every answerable question in the gold, dev
   and holdout sets, each ``answer_keywords`` group must occur verbatim in
   the real extracted text of its ``expected_pages``.  This is what makes an
   expected answer a fact about the document rather than an assertion.
E. **README figures** — the numbers printed in README.md must equal the
   numbers in the committed evaluation artifacts, to three decimals.
F. **Set integrity** — sizes, type composition, unique ids, and no overlap
   between gold / dev / holdout.

Exit code 0 only if every check passes.  Raw PDFs are gitignored, so a
clone without them skips check A with a clear SKIP line instead of failing.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

_WS = re.compile(r"\s+")
FAILURES: List[str] = []
SKIPPED: List[str] = []


def norm(text: str) -> str:
    """Same normalisation the answer scorer uses, so checks agree."""
    return _WS.sub(" ", (text or "")).strip().lower()


def record(check: str, ok: bool, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {check}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"{check}: {detail}")
    return ok


def skip(check: str, why: str) -> None:
    print(f"  [SKIP] {check} — {why}")
    SKIPPED.append(f"{check}: {why}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# A / B — the PDFs and the corpus derived from them
# ---------------------------------------------------------------------------
def check_pdfs_and_corpus(manifest: Dict) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    print("\nA. PDF authenticity (SHA-256 + page count recomputed from the files)")
    docs = manifest["documents"]
    import fitz  # PyMuPDF

    raw_present = 0
    for spec in docs:
        path = config.RAW_DIR / spec["local_filename"]
        if not path.exists():
            skip(f"{spec['document_id']} checksum", "raw PDF not downloaded")
            continue
        raw_present += 1
        digest = sha256(path)
        record(
            f"{spec['document_id']} sha256",
            digest == spec["sha256_checksum"],
            digest[:16] + "..." if digest == spec["sha256_checksum"]
            else f"file {digest[:16]}… != manifest {spec['sha256_checksum'][:16]}…",
        )
        size = path.stat().st_size
        record(
            f"{spec['document_id']} size",
            size == spec["size_bytes"],
            f"{size:,} bytes",
        )
        with fitz.open(path) as pdf:
            pages = pdf.page_count
        record(
            f"{spec['document_id']} page count",
            pages == spec["pdf_page_count"],
            f"{pages} pages",
        )

    print("\nB. Extraction counts (processed corpus vs manifest)")
    by_id = {d["document_id"]: d for d in docs}
    actual: Dict[str, Counter] = defaultdict(Counter)
    for block in load_jsonl(config.BLOCKS_PATH):
        actual[block["document_id"]]["blocks"] += 1
    for table in load_jsonl(config.TABLES_PATH):
        actual[table["document_id"]]["tables"] += 1
    for chunk in load_jsonl(config.CHUNKS_PATH):
        actual[chunk["document_id"]]["chunks_structured"] += 1
    baseline = config.PROCESSED_DIR / "chunks_baseline.jsonl"
    if baseline.exists():
        for chunk in load_jsonl(baseline):
            actual[chunk["document_id"]]["chunks_baseline"] += 1

    for doc_id, spec in by_id.items():
        for field in ("blocks", "tables", "chunks_structured", "chunks_baseline"):
            expected = spec.get("extraction", {}).get(field)
            if expected is None:
                continue
            got = actual[doc_id][field]
            record(
                f"{doc_id} {field}",
                got == expected,
                f"{got} vs manifest {expected}",
            )
    return by_id, {d["document_id"]: d["sha256_checksum"] for d in docs}


# ---------------------------------------------------------------------------
# C — chunks are derived from blocks, not invented
# ---------------------------------------------------------------------------
def check_chunk_provenance(sample: int = 300) -> None:
    print("\nC. Chunk provenance (sampled: chunk text must come from its blocks)")
    blocks = load_jsonl(config.BLOCKS_PATH)
    text_by_block = {b["block_id"]: norm(b["text"]) for b in blocks}
    chunks = [c for c in load_jsonl(config.CHUNKS_PATH) if c["content_type"] != "table"]
    if not chunks:
        record("chunk sample", False, "no text chunks found")
        return

    step = max(1, len(chunks) // sample)
    checked = missing = 0
    first_bad = None
    for chunk in chunks[::step]:
        body = norm(chunk["text"])
        if len(body) < 40:
            continue  # headings/short fragments are not block substrings
        checked += 1
        source = " ".join(
            text_by_block.get(bid, "") for bid in chunk.get("block_ids", [])
        )
        probe = body[:120]
        if probe and probe not in source:
            # line-wrap differences: compare word-wise instead
            words = body.split()[:20]
            if " ".join(words) not in source:
                missing += 1
                first_bad = first_bad or chunk["chunk_id"]
    record(
        "chunks derive from blocks",
        missing == 0,
        f"{checked - missing}/{checked} sampled chunks found in their source blocks"
        + (f", first mismatch {first_bad}" if first_bad else ""),
    )


# ---------------------------------------------------------------------------
# D — every expected answer is a fact about the stated pages
# ---------------------------------------------------------------------------
def _raw_page_texts(needed: Dict[str, set]) -> Dict[Tuple[str, int], str]:
    """Text of the requested pages straight from the raw PDFs (PyMuPDF).

    Raw PDFs are gitignored, so a clone without them simply gets no entries
    here and the caller falls back to the committed blocks.
    """
    out: Dict[Tuple[str, int], str] = {}
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    files = {d["document_id"]: d["local_filename"] for d in manifest["documents"]}
    import fitz

    for doc_id, pages in needed.items():
        filename = files.get(doc_id)
        if not filename:
            continue
        path = config.RAW_DIR / filename
        if not path.exists():
            continue
        with fitz.open(path) as pdf:
            for page in sorted(pages):
                if 1 <= page <= pdf.page_count:
                    out[(doc_id, page)] = pdf[page - 1].get_text("text")
    return out


def check_question_grounding() -> None:
    print("\nD. Question grounding (keywords must occur on the expected pages)")

    sets = {
        name: load_jsonl(config.DATA_DIR / f"{name}_questions.jsonl")
        for name in ("gold", "dev", "holdout", "adversarial")
    }

    # What the answer text should be checked against.
    page_text: Dict[Tuple[str, int], str] = defaultdict(str)
    for block in load_jsonl(config.BLOCKS_PATH):
        try:
            page = int(block["page_number"])
        except (TypeError, ValueError):
            continue
        page_text[(block["document_id"], page)] += " " + block["text"]
    for table in load_jsonl(config.TABLES_PATH):
        blob = table.get("markdown") or ""
        for row in table.get("rows") or []:
            blob += " " + " ".join(str(c) for c in row)
        for page in table.get("pages") or []:
            page_text[(table["document_id"], int(page))] += " " + blob

    # Authoritative overlay: raw PDF text where the PDFs are present.
    needed: Dict[str, set] = defaultdict(set)
    for rows in sets.values():
        for q in rows:
            if q["type"] in ("text", "table"):
                for p in q.get("expected_pages", []):
                    needed[q["document_id"]].add(int(p))
    raw = _raw_page_texts(needed)
    page_text.update(raw)
    source = (
        "raw PDF text (PyMuPDF)" if raw else
        "committed blocks (raw PDFs not present — run scripts.setup_data)"
    )
    print(f"  source: {source}, {len(raw)} page(s) read from raw PDFs")

    for name, rows in sets.items():
        answerable = [r for r in rows if r["type"] in ("text", "table")]
        ungrounded: List[str] = []
        for q in answerable:
            blob = norm(
                " ".join(
                    page_text.get((q["document_id"], int(p)), "")
                    for p in q.get("expected_pages", [])
                )
            )
            if not blob:
                ungrounded.append(f"{q['id']} (no text on pages {q.get('expected_pages')})")
                continue
            for group in q.get("answer_keywords", []):
                if not any(norm(k) in blob for k in group):
                    ungrounded.append(f"{q['id']} (missing {group[0]!r})")
                    break
        record(
            f"{name} set grounded",
            not ungrounded,
            f"{len(answerable) - len(ungrounded)}/{len(answerable)} answerable questions "
            "verified against real page text"
            + ("" if not ungrounded else f"; FAIL: {ungrounded[:6]}"),
        )

        # Non-answerable questions must NOT have fabricated pages/keywords.
        bad_meta = [
            r["id"] for r in rows
            if r["type"] in ("unanswerable", "exception")
            and (r.get("expected_pages") or r.get("answer_keywords"))
        ]
        record(
            f"{name} non-answerables carry no fake evidence",
            not bad_meta,
            "empty pages/keywords as expected" if not bad_meta else str(bad_meta),
        )


# ---------------------------------------------------------------------------
# E — README figures equal the committed artifacts
# ---------------------------------------------------------------------------
def _readme_tables() -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    def parse(section_start: str, columns: Sequence[str]) -> Dict[str, Dict[str, float]]:
        idx = text.find(section_start)
        if idx < 0:
            raise ValueError(f"README section not found: {section_start}")
        # Stop at the next heading: the following section has rows with the
        # same labels (Hit@3, Overall accuracy, …) which would otherwise
        # overwrite this table's values.
        rest = text[idx + len(section_start):]
        cut = len(rest)
        for marker in ("\n### ", "\n## "):
            pos = rest.find(marker)
            if pos >= 0:
                cut = min(cut, pos)
        body = rest[:cut]
        out: Dict[str, Dict[str, float]] = {}
        for line in body.splitlines():
            if not line.startswith("|"):
                continue
            cells = [
                c.strip().replace("*", "").replace("†", "").replace("‡", "")
                for c in line.strip("|").split("|")
            ]
            if len(cells) < 1 + len(columns):
                continue
            label = cells[0].replace("↓", "").replace("↑", "").strip()
            try:
                values = [float(c) for c in cells[1:1 + len(columns)]]
            except ValueError:
                continue
            out[label] = dict(zip(columns, values))
        return out

    gold = parse(
        "### Results (measured, 44-question gold set)",
        ("bm25", "dense", "hybrid"),
    )
    holdout = parse(
        "### Held-out results (23 questions, evaluated after all fixes)",
        ("bm25", "dense", "hybrid", "hybrid_pre"),
    )
    return gold, holdout


def check_readme_numbers() -> None:
    print("\nE. README figures vs committed evaluation artifacts")
    try:
        readme_gold, readme_hold = _readme_tables()
    except ValueError as exc:
        record("README tables located", False, str(exc))
        return

    metrics = {
        "Hit@3": "hit3", "Hit@5": "hit5", "MRR": "mrr",
        "Overall accuracy": "accuracy",
        "Answerable accuracy": "answerable_accuracy",
        "Correct refusal rate": "correct_refusal_rate",
        "False refusal rate": "false_refusal_rate",
        "Citation accuracy": "citation_accuracy",
        "Citation coverage": "citation_coverage",
    }

    def verify(label: str, readme: Dict[str, Dict[str, float]],
               summary_path: Path, variants: Sequence[str]) -> None:
        if not summary_path.exists():
            skip(label, f"{summary_path.name} missing")
            return
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checked = wrong = 0
        for row, key in metrics.items():
            if row not in readme:
                continue
            for variant in variants:
                if variant not in summary or variant not in readme[row]:
                    continue
                expected = round(float(summary[variant][key]), 3)
                printed = readme[row][variant]
                checked += 1
                if abs(expected - printed) > 0.0005:
                    wrong += 1
                    FAILURES.append(
                        f"README {label} {row}/{variant}: printed {printed} "
                        f"!= artifact {expected}"
                    )
        record(
            label,
            wrong == 0,
            f"{checked - wrong}/{checked} printed numbers match the artifacts"
            + (f", {wrong} MISMATCH" if wrong else ""),
        )

    verify("gold table", readme_gold, config.RESULTS_DIR / "gold_questions_summary.json",
           ("bm25", "dense", "hybrid"))
    verify("holdout table", readme_hold,
           config.RESULTS_DIR.parent / "results_holdout" / "holdout_questions_summary.json",
           ("bm25", "dense", "hybrid"))

    # Pre-fix baseline column: transcribed from results_holdout_pre (scored
    # with the pre-fix start-page metric, hence its own file).
    pre_path = config.RESULTS_DIR.parent / "results_holdout_pre" / "holdout_questions_summary.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text(encoding="utf-8")).get("hybrid", {})
        checked = wrong = 0
        for row, key in metrics.items():
            if row in readme_hold and "hybrid_pre" in readme_hold[row]:
                expected = round(float(pre[key]), 3)
                printed = readme_hold[row]["hybrid_pre"]
                checked += 1
                if abs(expected - printed) > 0.0005:
                    wrong += 1
                    FAILURES.append(
                        f"README holdout pre-fix {row}: printed {printed} "
                        f"!= artifact {expected}"
                    )
        record(
            "holdout pre-fix column",
            wrong == 0 and checked > 0,
            f"{checked - wrong}/{checked} printed numbers match results_holdout_pre",
        )
    else:
        skip("holdout pre-fix column", "results_holdout_pre missing")

    # Pre-fix holdout baseline quoted in the README.
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    pre_path = config.RESULTS_DIR.parent / "results_holdout_pre" / "holdout_questions_summary.json"
    if pre_path.exists() and "0.478" in text:
        pre = json.loads(pre_path.read_text(encoding="utf-8"))["hybrid"]
        record(
            "README pre-fix baseline",
            round(pre["accuracy"], 3) == 0.478,
            f"pre-fix holdout accuracy {round(pre['accuracy'], 3)} as printed",
        )


# ---------------------------------------------------------------------------
# F — set integrity
# ---------------------------------------------------------------------------
def check_set_integrity() -> None:
    print("\nF. Question-set integrity")
    sets: Dict[str, List[Dict]] = {}
    for name in ("gold", "dev", "holdout"):
        rows = load_jsonl(config.DATA_DIR / f"{name}_questions.jsonl")
        sets[name] = rows
        ids = [r["id"] for r in rows]
        record(f"{name} ids unique", len(ids) == len(set(ids)), f"{len(ids)} questions")
        record(
            f"{name} types complete",
            {r["type"] for r in rows}
            == {"text", "table", "unanswerable", "exception"},
            str(dict(Counter(r["type"] for r in rows))),
        )
        incomplete = [
            r["id"] for r in rows
            if not r.get("expected_answer") or not r.get("rationale")
            or not r.get("document_id")
            # An empty question is a deliberate test case (gold_040: empty
            # input must be refused), allowed only for exception records.
            or (not r.get("question") and r["type"] != "exception")
        ]
        record(
            f"{name} records complete",
            not incomplete,
            "question/answer/rationale/document present"
            if not incomplete else str(incomplete[:5]),
        )
        docs = {r["document_id"] for r in rows}
        unknown = docs - set(config.DOC_BY_ID)
        record(f"{name} document ids valid", not unknown, str(sorted(docs)))

    # Pairwise id isolation must include the challenge set; its structural
    # checks are below (it is not a balanced 4-type suite, so it does not
    # go through the generic per-set loop above).
    sets["adversarial"] = load_jsonl(
        config.DATA_DIR / "adversarial_questions.jsonl"
    )

    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = {r["id"] for r in sets[a]} & {r["id"] for r in sets[b]}
            record(f"{a} ∩ {b} empty", not overlap, str(sorted(overlap)))

    # The adversarial set is a targeted challenge set (entity confusion and
    # cross-document lures), not a balanced suite: completeness and isolation
    # are required, but not the 4-type balance floors below (those are
    # gold/dev/holdout requirements from the challenge spec).
    adv = sets["adversarial"]
    adv_ids = [r["id"] for r in adv]
    record("adversarial ids unique", len(adv_ids) == len(set(adv_ids)),
           f"{len(adv)} questions")
    adv_bad_types = sorted({r["type"] for r in adv}
                           - {"text", "table", "unanswerable", "exception"})
    record("adversarial types valid", not adv_bad_types, str(adv_bad_types or
           dict(Counter(r["type"] for r in adv))))
    adv_incomplete = [
        r["id"] for r in adv
        if not r.get("expected_answer") or not r.get("rationale")
        or not r.get("document_id") or not r.get("question")
    ]
    record("adversarial records complete", not adv_incomplete,
           "question/answer/rationale/document present"
           if not adv_incomplete else str(adv_incomplete[:5]))
    adv_unknown = {r["document_id"] for r in adv} - set(config.DOC_BY_ID)
    record("adversarial document ids valid", not adv_unknown, str(sorted(adv_unknown)))
    adv_bad_meta = [
        r["id"] for r in adv
        if r["type"] in ("unanswerable", "exception")
        and (r.get("expected_pages") or r.get("answer_keywords"))
    ]
    record("adversarial non-answerables carry no fake evidence", not adv_bad_meta,
           "empty pages/keywords as expected" if not adv_bad_meta else str(adv_bad_meta))

    # Requirement floors from the challenge.
    gold = sets["gold"]
    record("gold has >=8 table questions",
           sum(1 for r in gold if r["type"] == "table") >= 8)
    record("gold has >=30 questions", len(gold) >= 30, f"{len(gold)}")
    record("gold has >=5 unanswerable",
           sum(1 for r in gold if r["type"] == "unanswerable") >= 5)
    record("gold has >=5 exception", sum(1 for r in gold if r["type"] == "exception") >= 5)
    record("gold has >=12 text", sum(1 for r in gold if r["type"] == "text") >= 12)
    record("dev has >=10 questions", len(sets["dev"]) >= 10, f"{len(sets['dev'])}")


def main() -> int:
    print("=" * 78)
    print("POLICY PAL — REAL-DATA RELEASE AUDIT")
    print("=" * 78)
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    check_pdfs_and_corpus(manifest)
    check_chunk_provenance()
    check_question_grounding()
    check_readme_numbers()
    check_set_integrity()

    print("\n" + "=" * 78)
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILURE(S)")
        for f in FAILURES:
            print(f"  - {f}")
    else:
        print("RESULT: ALL CHECKS PASSED — every claim is backed by real files")
    if SKIPPED:
        print(f"({len(SKIPPED)} check(s) skipped: raw PDFs not present)")
    print("=" * 78)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())

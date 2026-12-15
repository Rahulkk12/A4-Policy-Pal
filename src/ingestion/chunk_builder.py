"""Chunk builders: (1) baseline fixed-size chunking, (2) structure-aware
chunking that keeps clauses together and never splits a table row.

Both builders are deterministic: the same frozen PDF processed with the same
configuration always yields identical chunk ids and identical chunk text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from src import config
from src.ingestion.pdf_extractor import Block
from src.ingestion.table_extractor import TableRecord

logger = logging.getLogger(__name__)

_SENT_RE = re.compile(r"(?<=[.;:])\s+")


# --------------------------------------------------------------------------
# Token counting (tokenizer-aware, with a safe fallback)
# --------------------------------------------------------------------------
class TokenCounter:
    """Counts model tokens using the embedding model's own tokenizer."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self._tok = None
        try:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(model_name)
            logger.info("Loaded tokenizer for %s", model_name)
        except Exception as exc:  # noqa: BLE001 - offline / missing transformers
            logger.warning(
                "Tokenizer for %s unavailable (%s); using word-based estimate.",
                model_name,
                exc,
            )

    @property
    def is_exact(self) -> bool:
        return self._tok is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            try:
                return len(self._tok.encode(text, add_special_tokens=False))
            except Exception:  # pragma: no cover
                pass
        return max(1, int(len(text.split()) * 1.32))


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    page_number: int
    content_type: str
    text: str
    method: str
    tokens: int
    printed_page_label: Optional[str] = None
    section: Optional[str] = None
    clause: Optional[str] = None
    table_id: Optional[str] = None
    group_index: Optional[int] = None
    bbox: Optional[List[float]] = None
    block_ids: List[str] = field(default_factory=list)
    table_headers: Optional[List[str]] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def _segments_from_blocks(blocks: Sequence[Block]) -> List[dict]:
    segs = []
    for b in blocks:
        if b.content_type == "toc":
            continue  # contents entries are layout noise, not evidence
        text = b.text.strip()
        if not text:
            continue
        segs.append(
            {
                "text": text,
                "page": b.page_number,
                "printed": b.printed_page_label,
                "section": b.section,
                "clause": b.clause,
                "bbox": b.bbox,
                "block_ids": [b.block_id],
                "is_heading": b.is_heading,
            }
        )
    return segs


def _tail_overlap(segs: Sequence[dict], overlap_tokens: int, counter: TokenCounter) -> List[dict]:
    if overlap_tokens <= 0:
        return []
    out: List[dict] = []
    total = 0
    for seg in reversed(segs):
        t = counter.count(seg["text"])
        if total + t > overlap_tokens and out:
            break
        out.append(seg)
        total += t
    return list(reversed(out))


def _split_long_text(text: str, target: int, counter: TokenCounter) -> List[str]:
    """Split an oversized paragraph on sentence boundaries."""
    if counter.count(text) <= target:
        return [text]
    sentences = [s for s in _SENT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Fall back to word windows for pathological single-sentence paragraphs.
        words = text.split()
        size = max(20, int(target / 1.32))
        step = max(10, size - 5)
        return [" ".join(words[i : i + size]) for i in range(0, len(words), step)]
    parts: List[str] = []
    cur: List[str] = []
    cur_toks = 0
    for s in sentences:
        t = counter.count(s)
        if cur and cur_toks + t > target:
            parts.append(" ".join(cur))
            cur, cur_toks = [s], t
        else:
            cur.append(s)
            cur_toks += t
    if cur:
        parts.append(" ".join(cur))
    # Re-attach overlap between parts.
    if len(parts) > 1:
        overlapped: List[str] = []
        for i, p in enumerate(parts):
            if i == 0:
                overlapped.append(p)
                continue
            tail = " ".join(parts[i - 1].split()[-25:])
            overlapped.append(f"{tail} {p}")
        parts = overlapped
    return parts


# --------------------------------------------------------------------------
# Method 1 - baseline fixed-size chunking
# --------------------------------------------------------------------------
def build_baseline_chunks(
    document_id: str,
    blocks: Sequence[Block],
    counter: Optional[TokenCounter] = None,
    target: int = config.BASELINE_CHUNK_SIZE,
    overlap: int = config.BASELINE_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Ordinary token-window chunking that keeps page metadata."""
    counter = counter or TokenCounter()
    segs = _segments_from_blocks(blocks)
    chunks: List[Chunk] = []
    idx = 0
    cur: List[dict] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens, idx
        if not cur:
            return
        idx += 1
        text = "\n\n".join(s["text"] for s in cur)
        pages = sorted({s["page"] for s in cur})
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}_p{pages[0]:03d}_base_c{idx:03d}",
                document_id=document_id,
                page_number=pages[0],
                content_type="text",
                text=text,
                method="baseline",
                tokens=cur_tokens,
                printed_page_label=cur[0]["printed"],
                section=cur[0]["section"],
                clause=cur[0]["clause"],
                bbox=cur[0]["bbox"],
                block_ids=[bid for s in cur for bid in s["block_ids"]],
            )
        )
        carry = _tail_overlap(cur, overlap, counter)
        cur = carry
        cur_tokens = sum(counter.count(s["text"]) for s in cur)

    for seg in segs:
        t = counter.count(seg["text"])
        if t > target:
            flush()
            for part in _split_long_text(seg["text"], target, counter):
                idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{document_id}_p{seg['page']:03d}_base_c{idx:03d}",
                        document_id=document_id,
                        page_number=seg["page"],
                        content_type="text",
                        text=part,
                        method="baseline",
                        tokens=counter.count(part),
                        printed_page_label=seg["printed"],
                        section=seg["section"],
                        clause=seg["clause"],
                        bbox=seg["bbox"],
                        block_ids=seg["block_ids"],
                    )
                )
            cur, cur_tokens = [], 0
            continue
        if cur and cur_tokens + t > target:
            flush()
        cur.append(seg)
        cur_tokens += t
    flush()
    return chunks


# --------------------------------------------------------------------------
# Method 2 - structure-aware chunking
# --------------------------------------------------------------------------
def build_structured_chunks(
    document_id: str,
    blocks: Sequence[Block],
    tables: Sequence[TableRecord],
    counter: Optional[TokenCounter] = None,
    target: int = config.STRUCTURED_CHUNK_TARGET,
    overlap: int = config.STRUCTURED_CHUNK_OVERLAP,
    table_rows: int = config.TABLE_ROWS_PER_GROUP,
) -> List[Chunk]:
    """Section/clause-aware text chunks plus dedicated table chunks."""
    counter = counter or TokenCounter()
    chunks: List[Chunk] = []
    idx = 0

    # ---------------- text chunks -------------------------------------
    segs = _segments_from_blocks(blocks)
    cur: List[dict] = []
    cur_tokens = 0
    cur_section: Optional[str] = None
    cur_page: Optional[int] = None

    def flush_text() -> None:
        nonlocal cur, cur_tokens, idx
        if not cur:
            return
        idx += 1
        page = cur[0]["page"]
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}_p{page:03d}_sec_c{idx:03d}",
                document_id=document_id,
                page_number=page,
                content_type="text",
                text="\n\n".join(s["text"] for s in cur),
                method="structured",
                tokens=cur_tokens,
                printed_page_label=cur[0]["printed"],
                section=cur[0]["section"],
                clause=cur[0]["clause"],
                bbox=cur[0]["bbox"],
                block_ids=[bid for s in cur for bid in s["block_ids"]],
            )
        )
        carry = _tail_overlap(cur, overlap, counter)
        cur = carry
        cur_tokens = sum(counter.count(s["text"]) for s in carry)

    for seg in segs:
        t = counter.count(seg["text"])
        if t > target:
            flush_text()
            for part in _split_long_text(seg["text"], target, counter):
                idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{document_id}_p{seg['page']:03d}_sec_c{idx:03d}",
                        document_id=document_id,
                        page_number=seg["page"],
                        content_type="text",
                        text=part,
                        method="structured",
                        tokens=counter.count(part),
                        printed_page_label=seg["printed"],
                        section=seg["section"],
                        clause=seg["clause"],
                        bbox=seg["bbox"],
                        block_ids=seg["block_ids"],
                    )
                )
            cur, cur_tokens = [], 0
            cur_section, cur_page = seg["section"], seg["page"]
            continue

        section_changed = seg["section"] != cur_section
        page_changed = seg["page"] != cur_page
        starts_clause = bool(re.match(r"^\s*\d{1,3}[A-Z]?\.\s", seg["text"]))
        would_overflow = cur_tokens + t > target
        # Prefer to break on a section/page/clause boundary once the chunk is
        # at least half full, instead of overflowing.
        enough = cur_tokens >= int(target * 0.55)
        if cur and (would_overflow or (section_changed and enough) or (page_changed and enough and starts_clause)):
            flush_text()
        if section_changed:
            cur_section = seg["section"]
        if page_changed:
            cur_page = seg["page"]
        cur.append(seg)
        cur_tokens += t
    flush_text()

    # ---------------- table chunks -------------------------------------
    for table in tables:
        rows = table.rows
        if not rows:
            continue
        header_toks = counter.count(" | ".join(table.headers))
        # Group rows by BOTH a row count and a token budget: a single row of a
        # regulatory table can itself be very long (long "condition" cells).
        groups: List[List] = []
        cur_group: List = []
        cur_toks = 0
        for r in rows:
            row_toks = counter.count(" | ".join(r.cells))
            if cur_group and (
                len(cur_group) >= table_rows
                or cur_toks + row_toks > config.STRUCTURED_CHUNK_MAX - header_toks
            ):
                groups.append(cur_group)
                cur_group, cur_toks = [], 0
            cur_group.append(r)
            cur_toks += row_toks
        if cur_group:
            groups.append(cur_group)
        for gi, group in enumerate(groups, start=1):
            page = group[0].page
            header_line = " | ".join(h for h in table.headers if h)
            lines = []
            if table.title:
                lines.append(f"Table title: {table.title}")
            if table.section:
                lines.append(f"Section: {table.section}")
            lines.append(f"Table headers: {header_line}")
            lines.append("")
            lines.append("| " + " | ".join(table.headers) + " |")
            lines.append("|" + "---|" * len(table.headers))
            for r in group:
                cells = list(r.cells)
                if len(cells) < len(table.headers):
                    cells += [""] * (len(table.headers) - len(cells))
                lines.append("| " + " | ".join(cells[: len(table.headers)]) + " |")
            if gi == len(groups) and table.footnotes:
                lines.append("")
                for fn in table.footnotes:
                    lines.append(f"Footnote: {fn}")
            text = "\n".join(lines)
            idx += 1
            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{document_id}_p{page:03d}_{table.table_id.split('_')[-1]}"
                        f"_group_{gi:02d}"
                    ),
                    document_id=document_id,
                    page_number=page,
                    content_type="table",
                    text=text,
                    method="structured",
                    tokens=counter.count(text),
                    printed_page_label=None,
                    section=table.section,
                    table_id=table.table_id,
                    group_index=gi,
                    bbox=table.bbox,
                    table_headers=table.headers,
                    warnings=list(table.warnings),
                )
            )
    return chunks


def chunks_to_jsonl(chunks: Sequence[Chunk], path) -> int:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for c in chunks:
            import json

            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    return len(chunks)

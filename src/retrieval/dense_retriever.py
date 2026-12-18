"""Dense (embedding) retrieval with NumPy cosine similarity.

Model: ``sentence-transformers/all-MiniLM-L6-v2`` (384 dims).

Chunks longer than the model's maximum input length are embedded as
overlapping windows whose vectors are mean-pooled, so table headers and
regulatory values at the end of a long chunk are never silently dropped.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import config

logger = logging.getLogger(__name__)


class DenseRetriever:
    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        max_seq_length: int = config.MAX_SEQ_LENGTH,
        model=None,
    ):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self._model = model
        self.chunks: List[Dict] = []
        self.matrix: Optional[np.ndarray] = None
        self._by_doc_index: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(
                self.model_name, device="cpu", trust_remote_code=False
            )
            try:
                self._model.max_seq_length = self.max_seq_length
            except Exception:  # pragma: no cover
                pass
        return self._model

    # ------------------------------------------------------------------
    def _encode_long(self, texts: Sequence[str]) -> np.ndarray:
        """Encode with windowed pooling for inputs beyond the length limit."""
        model = self.model
        limit = self.max_seq_length
        vectors = []
        for text in texts:
            ids = model.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) <= limit:
                vec = model.encode(
                    [text], normalize_embeddings=True, show_progress_bar=False
                )[0]
                vectors.append(vec)
                continue
            step = max(1, limit - 32)
            windows = [ids[i : i + limit] for i in range(0, len(ids), step)]
            window_texts = [
                model.tokenizer.decode(w, skip_special_tokens=True) for w in windows
            ]
            emb = model.encode(
                window_texts, normalize_embeddings=True, show_progress_bar=False
            )
            emb = np.asarray(emb, dtype=np.float32)
            vec = emb.mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors).astype(np.float32)

    # ------------------------------------------------------------------
    def build(
        self,
        chunks: Sequence[Dict],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> "DenseRetriever":
        self.chunks = list(chunks)
        if not self.chunks:
            self.matrix = np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
            return self
        texts = [c["text"] for c in self.chunks]
        model = self.model
        # Fast path: everything fits the model's window.
        enc = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        matrix = np.asarray(enc, dtype=np.float32)
        # Repair any row that was produced from a truncated input by re-encoding
        # with windowed pooling (only for rows whose token length exceeds limit.
        long_idx = [
            i
            for i, t in enumerate(texts)
            if len(model.tokenizer.encode(t, add_special_tokens=False))
            > self.max_seq_length
        ]
        if long_idx:
            logger.info(
                "%d chunks exceed the %d-token window; re-encoding with pooled windows",
                len(long_idx),
                self.max_seq_length,
            )
            fixed = self._encode_long([texts[i] for i in long_idx])
            for row, i in enumerate(long_idx):
                matrix[i] = fixed[row]
        self.matrix = matrix
        self._by_doc_index = {}
        for doc_id in sorted({c["document_id"] for c in self.chunks}):
            idxs = [i for i, c in enumerate(self.chunks) if c["document_id"] == doc_id]
            self._by_doc_index[doc_id] = np.asarray(idxs, dtype=np.int64)
        logger.info("Dense index built: %s", matrix.shape)
        return self

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        document_id: str,
        top_k: int = config.TOP_K,
    ) -> List[Dict]:
        if self.matrix is None or (document_id != config.ALL_DOCUMENTS and document_id not in self._by_doc_index):
            return []
        if not (query or "").strip():
            return []
        idxs = (np.arange(len(self.chunks), dtype=np.int64) if document_id == config.ALL_DOCUMENTS
                else self._by_doc_index[document_id])
        if idxs.size == 0:
            return []
        q = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        q = np.asarray(q, dtype=np.float32)
        sub = self.matrix[idxs]
        sims = sub @ q
        order = np.argsort(-sims, kind="stable")[:top_k]
        out = []
        for rank, pos in enumerate(order):
            score = float(sims[pos])
            if score <= 0:
                break
            out.append(
                {
                    "chunk": self.chunks[int(idxs[int(pos)])],
                    "score": score,
                    "rank": rank,
                }
            )
        return out

    # ------------------------------------------------------------------
    def save(self, path=None) -> None:
        path = path or config.INDEX_PATH
        if self.matrix is None:
            raise RuntimeError("Nothing to save: call build() first")
        import json

        payload = {
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "chunks": self.chunks,
        }
        np.savez_compressed(path, matrix=self.matrix, meta=np.array(json.dumps(payload)))
        logger.info("Saved dense index to %s (%.1f MiB)", path, path.stat().st_size / 1e6)

    @classmethod
    def load(cls, path=None, model=None) -> "DenseRetriever":
        import json

        path = path or config.INDEX_PATH
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        obj = cls(model_name=meta["model_name"], max_seq_length=meta["max_seq_length"], model=model)
        obj.chunks = meta["chunks"]
        obj.matrix = np.asarray(data["matrix"], dtype=np.float32)
        obj._by_doc_index = {}
        for doc_id in sorted({c["document_id"] for c in obj.chunks}):
            idxs = [i for i, c in enumerate(obj.chunks) if c["document_id"] == doc_id]
            obj._by_doc_index[doc_id] = np.asarray(idxs, dtype=np.int64)
        logger.info("Loaded dense index from %s (%s)", path, obj.matrix.shape)
        return obj

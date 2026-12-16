"""Hybrid retrieval: BM25 keyword search + dense embeddings, fused with
Reciprocal Rank Fusion (RRF), then diversified with Maximal Marginal
Relevance (MMR).

Why hybrid? Dense vectors catch paraphrases ("salary" ~ "compensation"),
BM25 catches exact tokens dense models blur (IDs, product codes, names,
numbers). RRF merges the two rankings without having to calibrate their
very different score scales.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from app.config import (
    CANDIDATE_POOL,
    EMBED_MODEL,
    MIN_DENSE_SCORE,
    MIN_KEYWORD_COVERAGE,
    MMR_LAMBDA,
    RELATIVE_CUTOFF,
    TOP_K,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class EmbeddingService:
    """Lazy wrapper around sentence-transformers. If the model cannot be
    loaded (no internet on first run, missing package...) the app keeps
    working in keyword-only mode instead of crashing."""

    def __init__(self, model_name: str = EMBED_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._failed: str | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._load() is not None

    @property
    def error(self) -> str | None:
        return self._failed

    def _load(self) -> Any:
        if self._model is not None or self._failed:
            return self._model
        with self._lock:
            if self._model is not None or self._failed:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer

                try:  # prefer the local cache - avoids network hangs
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # pragma: no cover - environment dependent
                self._failed = f"{type(exc).__name__}: {exc}"
                log.warning("Embedding model unavailable, using keyword search only: %s", self._failed)
        return self._model

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray | None:
        model = self._load()
        if model is None or not texts:
            return None
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Tokenisation / BM25
# ---------------------------------------------------------------------------

_STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its
    me my of on or our please so tell than that the their them then there these they this to was we what when
    where which who whom why will with would you your about give list show explain describe document documents
    file files according mention mentioned""".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN_RE.findall(text.lower()):
        if t in _STOPWORDS or (len(t) < 2 and not t.isdigit()):
            continue
        # tiny stemmer: plural/verb suffixes are the biggest recall killers
        for suf in ("ing", "ies", "es", "s"):
            if len(t) > 4 and t.endswith(suf):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        toks.append(t)
    return toks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str], mask: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        q = set(query_tokens)
        if not q:
            return out
        denom_const = self.k1 * (1 - self.b + self.b * self.lens / max(self.avgdl, 1e-6))
        for i in np.nonzero(mask)[0]:
            tf = self.tfs[i]
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + denom_const[i])
            out[i] = s
        return out

    def coverage(self, query_tokens: list[str], idx: int) -> float:
        q = set(query_tokens)
        if not q:
            return 0.0
        return sum(1 for t in q if t in self.tfs[idx]) / len(q)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


@dataclass
class RetrievalResult:
    chunks: list[dict[str, Any]]
    confident: bool
    best_dense: float
    best_coverage: float


class HybridIndex:
    """In-memory index over every chunk in the hub (40 docs fits easily in
    RAM). Rebuilt lazily whenever the database revision changes."""

    def __init__(self, embedder: EmbeddingService, loader: Callable[[], list[dict[str, Any]]], revision: Callable[[], int]):
        self.embedder = embedder
        self._loader = loader
        self._revision = revision
        self._built_at = -1
        self._lock = threading.Lock()
        self.chunks: list[dict[str, Any]] = []
        self.matrix: np.ndarray | None = None
        self.bm25: BM25 | None = None
        self._block_members: dict[tuple[str, str], list[int]] = {}

    def _ensure(self) -> None:
        rev = self._revision()
        if rev == self._built_at:
            return
        with self._lock:
            if rev == self._built_at:
                return
            chunks = self._loader()
            self.chunks = chunks
            self._block_members: dict[tuple[str, str], list[int]] = {}
            for i, c in enumerate(chunks):
                self._block_members.setdefault((c["document_id"], c["location_value"]), []).append(i)
            self.bm25 = BM25(
                [tokenize(f"{c['text']} {c['location_value']} {c['metadata'].get('title') or ''}") for c in chunks]
            )
            dims = {c["embedding"].shape[0] for c in chunks if c.get("embedding") is not None}
            if chunks and len(dims) == 1 and all(c.get("embedding") is not None for c in chunks):
                self.matrix = np.vstack([c["embedding"] for c in chunks]).astype(np.float32)
            else:
                self.matrix = None
            self._built_at = rev

    def search(
        self,
        query: str,
        document_ids: list[str],
        top_k: int = TOP_K,
        extra_query: str | None = None,
    ) -> RetrievalResult:
        self._ensure()
        if not self.chunks or not document_ids:
            return RetrievalResult([], False, 0.0, 0.0)
        allowed = set(document_ids)
        mask = np.array([c["document_id"] in allowed for c in self.chunks], dtype=bool)
        if not mask.any():
            return RetrievalResult([], False, 0.0, 0.0)

        search_text = f"{query} {extra_query}" if extra_query else query
        q_tokens = tokenize(search_text)

        # --- keyword ranking
        assert self.bm25 is not None
        bm = self.bm25.scores(q_tokens, mask)
        kw_rank = [i for i in np.argsort(-bm) if mask[i] and bm[i] > 0][:CANDIDATE_POOL]

        # --- dense ranking
        dense = None
        dense_rank: list[int] = []
        qvec = None
        if self.matrix is not None:
            qv = self.embedder.embed([search_text], is_query=True)
            if qv is not None and qv.shape[1] == self.matrix.shape[1]:
                qvec = qv[0]
                dense = self.matrix @ qvec
                dense = np.where(mask, dense, -1.0)
                dense_rank = [int(i) for i in np.argsort(-dense)[:CANDIDATE_POOL] if mask[i]]

        # --- Reciprocal Rank Fusion
        fused: dict[int, float] = {}
        for rank_list in (kw_rank, dense_rank):
            for r, idx in enumerate(rank_list):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + r + 1)
        if not fused:
            return RetrievalResult([], False, 0.0, 0.0)
        pool = sorted(fused, key=fused.get, reverse=True)[:CANDIDATE_POOL]  # type: ignore[arg-type]

        # --- MMR for diversity (avoid 6 near-identical overlapping chunks)
        selected = self._mmr(pool, fused, top_k)

        # --- relevance cut-off: never pad the context with weak matches.
        # Small LLMs happily mix unrelated passages into the answer, so a
        # chunk must be close to the best one on fused rank OR on meaning.
        top_bm = float(max(bm[i] for i in selected))
        if dense is not None:
            top_dense = float(max(dense[i] for i in selected))
            selected = [
                i for i in selected
                if dense[i] >= (1 - RELATIVE_CUTOFF) * top_dense  # close in meaning to the best hit
                or (top_bm > 0 and bm[i] >= 0.6 * top_bm)  # or nearly as strong on exact keywords
            ] or selected[:1]
        elif top_bm > 0:
            selected = [i for i in selected if bm[i] >= RELATIVE_CUTOFF * top_bm] or selected[:1]

        # --- small-to-big: bring in the rest of the same page/section so the
        # model sees each relevant location whole (capped at top_k chunks).
        expanded: list[int] = []
        for i in selected:
            if i not in expanded:
                expanded.append(i)
            key = (self.chunks[i]["document_id"], self.chunks[i]["location_value"])
            for j in self._block_members.get(key, []):
                if len(expanded) >= top_k:
                    break
                if j not in expanded and mask[j]:
                    expanded.append(j)
        selected = expanded[:top_k]
        for i in selected:
            fused.setdefault(i, 0.0)

        best_dense = float(max(dense[i] for i in selected)) if dense is not None else 0.0
        best_cov = max((self.bm25.coverage(tokenize(query), i) for i in selected), default=0.0)
        confident = best_dense >= MIN_DENSE_SCORE or best_cov >= MIN_KEYWORD_COVERAGE
        if dense is None:  # keyword-only mode: rely on coverage
            confident = best_cov >= MIN_KEYWORD_COVERAGE

        results = []
        for idx in selected:
            row = {k: v for k, v in self.chunks[idx].items() if k != "embedding"}
            row["score"] = round(fused[idx], 5)
            row["dense_score"] = round(float(dense[idx]), 4) if dense is not None else None
            results.append(row)
        return RetrievalResult(results, confident, best_dense, best_cov)

    def _mmr(self, pool: list[int], fused: dict[int, float], k: int) -> list[int]:
        if self.matrix is None or len(pool) <= k:
            return pool[:k]
        max_f = max(fused[i] for i in pool)
        rel = {i: fused[i] / max_f for i in pool}
        chosen: list[int] = []
        remaining = list(pool)
        while remaining and len(chosen) < k:
            best, best_score = remaining[0], -1e9
            for i in remaining:
                sim = max((float(self.matrix[i] @ self.matrix[j]) for j in chosen), default=0.0)
                score = MMR_LAMBDA * rel[i] - (1 - MMR_LAMBDA) * sim
                if score > best_score:
                    best, best_score = i, score
            chosen.append(best)
            remaining.remove(best)
        return chosen

    def overview_sample(self, document_ids: list[str], n: int) -> list[dict[str, Any]]:
        """Chunks that best describe *what a document is*: the first chunk of
        every page/section (titles, intros), evenly spread when there are
        more than fit, in document order."""
        self._ensure()
        allowed = set(document_ids)
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for c in self.chunks:
            if c["document_id"] in allowed:
                by_doc.setdefault(c["document_id"], []).append(c)
        if not by_doc:
            return []
        per_doc = max(2, n // len(by_doc))
        out: list[dict[str, Any]] = []
        for chunks in by_doc.values():
            starts = [c for c in chunks if c["metadata"].get("part", 1) == 1] or chunks
            if len(starts) > per_doc:
                step = len(starts) / per_doc
                starts = [starts[int(i * step)] for i in range(per_doc)]
            picks = starts + [c for c in chunks if c not in starts][: max(0, per_doc - len(starts))]
            picks.sort(key=lambda c: c["chunk_index"])
            out.extend({k: v for k, v in c.items() if k != "embedding"} for c in picks)
        return out[:n]

    def spread_sample(self, document_ids: list[str], n: int) -> list[dict[str, Any]]:
        """Evenly spaced chunks across the selected documents - used for
        whole-document tasks (summaries, interview question generation) where
        a single query cannot retrieve "everything important"."""
        self._ensure()
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for c in self.chunks:
            if c["document_id"] in document_ids:
                by_doc.setdefault(c["document_id"], []).append(c)
        if not by_doc:
            return []
        per_doc = max(1, n // len(by_doc))
        out: list[dict[str, Any]] = []
        for chunks in by_doc.values():
            if len(chunks) <= per_doc:
                picks = chunks
            else:
                step = len(chunks) / per_doc
                picks = [chunks[int(i * step)] for i in range(per_doc)]
            out.extend({k: v for k, v in c.items() if k != "embedding"} for c in picks)
        return out[:n]

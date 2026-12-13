"""Hybrid Dense (BGE-Small + FAISS) & Sparse (BM25) Retriever Adapter."""

import time
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from care_rag.application.ports import RetrieverPort
from care_rag.domain.models import EvidencePassage
from care_rag.domain.rules import reciprocal_rank_fusion


class HybridFAISSBM25RetrieverAdapter(RetrieverPort):
    """Implements hybrid RRF retrieval over global corpus or per-sample candidate pools."""

    def __init__(
        self,
        embedder_id: str = "BAAI/bge-small-en-v1.5",
        global_corpus: Optional[Sequence[str]] = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.embedder = SentenceTransformer(embedder_id, device=self.device)
        self.global_corpus: List[str] = []
        self._global_bm25: Optional[BM25Okapi] = None
        self._global_faiss: Optional[faiss.IndexFlatIP] = None
        self._global_key: Optional[Tuple[int, str, str]] = None
        self._pool_cache: Dict[Tuple[str, ...], Tuple[BM25Okapi, faiss.IndexFlatIP]] = {}
        if global_corpus:
            self.set_global_corpus(global_corpus)

    def set_global_corpus(self, passages: Sequence[str]) -> None:
        """Indexes a shared document corpus cleanly with deduplication & signature reuse."""
        deduped = list(dict.fromkeys(p.strip() for p in passages if p and p.strip()))
        if not deduped:
            self.global_corpus = []
            self._global_bm25 = None
            self._global_faiss = None
            self._global_key = None
            return
        sig = (len(deduped), deduped[0][:64], deduped[-1][:64])
        if sig == self._global_key and self._global_bm25 is not None:
            return
        self.global_corpus = deduped
        self._global_bm25, self._global_faiss = self._build_indices(self.global_corpus)
        self._global_key = sig

    def _build_indices(self, passages: Sequence[str]) -> Tuple[BM25Okapi, faiss.IndexFlatIP]:
        tokenized = [p.lower().split() for p in passages]
        bm25 = BM25Okapi(tokenized)
        embs = self.embedder.encode(
            list(passages), normalize_embeddings=True, show_progress_bar=False, batch_size=64
        )
        arr = np.asarray(embs, dtype="float32")
        index = faiss.IndexFlatIP(arr.shape[1])
        index.add(arr)
        return bm25, index

    def retrieve(
        self,
        query: str,
        top_k: int,
        candidate_pool: Optional[Sequence[str]] = None,
    ) -> Tuple[List[EvidencePassage], float]:
        if candidate_pool:
            pool = list(candidate_pool)
            cache_key = tuple(pool)
            if cache_key not in self._pool_cache:
                if len(self._pool_cache) > 1500:
                    self._pool_cache.clear()
                self._pool_cache[cache_key] = self._build_indices(pool)
            bm25, faiss_idx = self._pool_cache[cache_key]
        elif self.global_corpus and self._global_bm25 and self._global_faiss:
            pool = self.global_corpus
            bm25, faiss_idx = self._global_bm25, self._global_faiss
        else:
            return [], 0.0

        t0 = time.perf_counter()

        fetch_n = min(max(top_k * 2, top_k), len(pool))
        q_emb = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        _, dense_ids = faiss_idx.search(np.asarray(q_emb, dtype="float32"), k=fetch_n)
        dense_ranks = [int(i) for i in dense_ids[0] if i >= 0]

        bm25_scores = bm25.get_scores(query.lower().split())
        sparse_ranks = np.argsort(bm25_scores)[::-1][:fetch_n].tolist()

        fused_ids = reciprocal_rank_fusion([dense_ranks, sparse_ranks], k=60, top_n=top_k)
        results = [
            EvidencePassage(passage_id=idx, text=pool[idx], score=1.0 / (r + 1))
            for r, idx in enumerate(fused_ids)
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, elapsed_ms

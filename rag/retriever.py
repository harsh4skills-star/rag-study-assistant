"""Hybrid retrieval (FAISS semantic + BM25 lexical), deduplication, and relevance checks."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from config.settings import settings
from rag.vector_store import FaissVectorStore


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", (text or "").lower())


def _jaccard_similarity(a: str, b: str) -> float:
    sa = set(_tokenize(a))
    sb = set(_tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class HybridRetriever:
    """Combines dense vector search with cached BM25 lexical scoring and deduplication."""

    def __init__(self, vector_store: FaissVectorStore) -> None:
        self.vector_store = vector_store
        self._bm25_cache: Dict[tuple, BM25Okapi] = {}

    def clear_cache(self) -> None:
        """Invalidate cached BM25 indices when documents are added or deleted."""
        self._bm25_cache.clear()

    def _get_bm25(self, candidate_pool: List[Dict[str, Any]]) -> Optional[BM25Okapi]:
        if not candidate_pool:
            return None
        cache_key = tuple(c.get("chunk_id", "") for c in candidate_pool)
        cached = self._bm25_cache.get(cache_key)
        if cached is not None:
            return cached
        tokenized_corpus = [
            _tokenize(c["text"] + " " + str(c["metadata"].get("heading", "")))
            for c in candidate_pool
        ]
        if not any(tokenized_corpus):
            return None
        bm25 = BM25Okapi(tokenized_corpus)
        if len(self._bm25_cache) >= 8:
            self._bm25_cache.clear()
        self._bm25_cache[cache_key] = bm25
        return bm25

    def rewrite_query(
        self, query: str, chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """Expand short/anaphoric follow-up queries using recent user context."""
        cleaned = (query or "").strip()
        if not chat_history:
            return cleaned

        follow_up_markers = (
            "this", "that", "it", "above", "same", "explain more", "give examples",
            "in hindi", "simplify", "elaborate", "summarize it", "iske", "iska",
        )
        words = cleaned.split()
        lower_q = cleaned.lower()
        needs_context = len(words) <= 6 or any(m in lower_q for m in follow_up_markers)
        if not needs_context:
            return cleaned

        last_user_msgs = [
            m["content"].strip()
            for m in chat_history[-6:]
            if m.get("role") == "user" and m.get("content", "").strip() and m["content"].strip() != cleaned
        ]
        if not last_user_msgs:
            return cleaned
        return f"{last_user_msgs[-1]} | Follow-up: {cleaned}"

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids_filter: Optional[List[str]] = None,
        page_filter: Optional[int] = None,
        use_hybrid: bool | None = None,
        similarity_threshold: float | None = None,
    ) -> Dict[str, Any]:
        """Retrieve, fuse, deduplicate, and score-check relevant document chunks."""
        k = top_k or settings.top_k
        hybrid = settings.use_hybrid_search if use_hybrid is None else use_hybrid
        threshold = settings.similarity_threshold if similarity_threshold is None else similarity_threshold

        candidate_pool = self.vector_store.get_chunks(doc_ids_filter=doc_ids_filter)
        if page_filter is not None:
            candidate_pool = [
                c for c in candidate_pool if c.get("metadata", {}).get("page_number") == page_filter
            ]

        if not candidate_pool:
            return {
                "chunks": [],
                "max_score": 0.0,
                "is_relevant": False,
                "reason": "No documents indexed yet.",
            }

        semantic_hits = self.vector_store.search(
            query=query,
            top_k=max(k * 3, 12),
            doc_ids_filter=doc_ids_filter,
            page_filter=page_filter,
        )

        # Pure semantic path if hybrid is disabled
        if not hybrid:
            deduped = self._deduplicate(semantic_hits)[:k]
            max_score = max((c["score"] for c in deduped), default=0.0)
            return {
                "chunks": deduped,
                "max_score": max_score,
                "is_relevant": max_score >= threshold,
                "reason": "OK" if max_score >= threshold else "Low semantic relevance.",
            }

        # BM25 lexical scoring over filtered candidate pool (cached)
        q_tokens = _tokenize(query)
        bm25_scores_map: Dict[str, float] = {}
        bm25 = self._get_bm25(candidate_pool) if q_tokens else None
        if bm25 is not None:
            raw_bm25 = bm25.get_scores(q_tokens)
            max_b = float(max(raw_bm25)) if len(raw_bm25) > 0 else 0.0
            if max_b > 0:
                for chunk, b_score in zip(candidate_pool, raw_bm25):
                    bm25_scores_map[chunk["chunk_id"]] = float(b_score) / max_b

        semantic_map: Dict[str, Dict[str, Any]] = {
            item["chunk_id"]: item for item in semantic_hits
        }

        alpha = settings.hybrid_semantic_weight
        combined: List[Dict[str, Any]] = []
        for chunk in candidate_pool:
            cid = chunk["chunk_id"]
            sem_score = semantic_map[cid]["semantic_score"] if cid in semantic_map else 0.0
            lex_score = bm25_scores_map.get(cid, 0.0)
            if sem_score == 0.0 and lex_score == 0.0:
                continue
            final_score = alpha * sem_score + (1.0 - alpha) * lex_score
            combined.append(
                {
                    "chunk_id": cid,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "score": float(final_score),
                    "semantic_score": float(sem_score),
                    "lexical_score": float(lex_score),
                }
            )

        combined.sort(key=lambda x: x["score"], reverse=True)
        deduped = self._deduplicate(combined)[:k]

        max_semantic = max((c.get("semantic_score", 0.0) for c in deduped), default=0.0)
        max_combined = max((c["score"] for c in deduped), default=0.0)
        is_relevant = max_semantic >= threshold or max_combined >= (threshold + 0.08)

        return {
            "chunks": deduped,
            "max_score": max_combined,
            "max_semantic_score": max_semantic,
            "is_relevant": is_relevant,
            "reason": "OK" if is_relevant else "No sufficiently relevant content found in uploaded documents.",
        }

    @staticmethod
    def _deduplicate(chunks: List[Dict[str, Any]], overlap_cutoff: float = 0.85) -> List[Dict[str, Any]]:
        """Remove duplicate or near-duplicate chunks while preserving ranking order."""
        unique: List[Dict[str, Any]] = []
        for candidate in chunks:
            cand_text = candidate.get("text", "")
            if any(_jaccard_similarity(cand_text, kept.get("text", "")) >= overlap_cutoff for kept in unique):
                continue
            unique.append(candidate)
        return unique

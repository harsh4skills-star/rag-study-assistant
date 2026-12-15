"""Embedding generation using sentence-transformers/all-MiniLM-L6-v2."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from config.settings import settings

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


class EmbeddingModel:
    """Wrapper around SentenceTransformer with L2 normalization and caching."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self) -> SentenceTransformer:
        key = f"{self.model_name}::{self.device}"
        if key not in _MODEL_CACHE:
            try:
                _MODEL_CACHE[key] = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=True
                )
            except Exception:
                _MODEL_CACHE[key] = SentenceTransformer(self.model_name, device=self.device)
        return _MODEL_CACHE[key]

    @property
    def dimension(self) -> int:
        model = self._load_model()
        fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(fn())

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of document chunks into float32 L2-normalized vectors."""
        if not texts:
            return np.empty((0, self.dimension), dtype="float32")
        model = self._load_model()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D float32 L2-normalized vector."""
        model = self._load_model()
        vec = model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vec[0], dtype="float32")

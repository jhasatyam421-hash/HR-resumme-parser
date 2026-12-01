"""Convert resume and job-description text into comparable vectors."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .config import EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load the configured sentence-transformer once and reuse it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode non-empty texts as normalized vectors for cosine comparisons."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    if any(not text.strip() for text in texts):
        raise ValueError("Text to embed cannot be empty or whitespace-only.")

    # Normalized vectors make their dot product equal cosine similarity.
    vectors = _load_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)

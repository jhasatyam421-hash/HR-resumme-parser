"""Tests for FAISS index construction, persistence, and retrieval."""

from pathlib import Path

import numpy as np
import pytest

from src import vector_store
from src.chunker import TextChunk


def test_vector_store_build_save_load_and_search(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Preserve result ordering and source metadata through a save/load round trip."""
    vectors = {
        "leave policy": np.array([1.0, 0.0], dtype=np.float32),
        "Employees may request annual leave.": np.array([0.9, 0.1], dtype=np.float32),
        "Office safety procedures apply.": np.array([0.0, 1.0], dtype=np.float32),
        "annual leave": np.array([1.0, 0.0], dtype=np.float32),
    }

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        """Return deterministic vectors so these tests need no ML model."""
        return np.array([vectors[text] for text in texts], dtype=np.float32)

    monkeypatch.setattr(vector_store, "embed_texts", fake_embed_texts)
    chunks = [
        TextChunk(
            text="Employees may request annual leave.",
            source_document="leave-policy.pdf",
            page_number=2,
        ),
        TextChunk(
            text="Office safety procedures apply.",
            source_document="safety-policy.pdf",
            page_number=4,
        ),
    ]

    store = vector_store.build_vector_store(chunks)
    vector_store.save_vector_store(store, tmp_path)
    loaded_store = vector_store.load_vector_store(tmp_path)
    results = vector_store.search_vector_store(loaded_store, "annual leave", top_k=5)

    assert len(results) == 2
    assert results[0].chunk.text == "Employees may request annual leave."
    assert results[0].chunk.source_document == "leave-policy.pdf"
    assert results[0].chunk.page_number == 2
    assert results[0].score > results[1].score


def test_build_vector_store_rejects_empty_chunks() -> None:
    """Require at least one chunk because FAISS needs a vector dimension."""
    with pytest.raises(ValueError, match="without policy chunks"):
        vector_store.build_vector_store([])


def test_load_vector_store_requires_saved_files(tmp_path: Path) -> None:
    """Explain how to recover when index or metadata files are missing."""
    with pytest.raises(FileNotFoundError, match="Build and save"):
        vector_store.load_vector_store(tmp_path)


def test_search_vector_store_handles_invalid_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject blank queries and non-positive top-k values."""
    monkeypatch.setattr(
        vector_store,
        "embed_texts",
        lambda texts: np.array([[1.0, 0.0]], dtype=np.float32),
    )
    store = vector_store.build_vector_store(
        [TextChunk("policy text", "policy.pdf", 1)]
    )

    with pytest.raises(ValueError, match="query cannot be empty"):
        vector_store.search_vector_store(store, " ", top_k=1)
    with pytest.raises(ValueError, match="top_k must be greater"):
        vector_store.search_vector_store(store, "question", top_k=0)

"""Tests for sentence-transformer embedding behavior."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src import embedder


def test_embed_texts_uses_normalized_model_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass text to the configured encoder and return NumPy vectors."""
    model = MagicMock()
    model.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float64)
    monkeypatch.setattr(embedder, "_load_model", lambda: model)

    vectors = embedder.embed_texts(["A resume"])

    assert vectors.dtype == np.float32
    assert vectors.tolist() == [[1.0, 0.0]]
    model.encode.assert_called_once_with(
        ["A resume"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def test_embed_texts_handles_empty_input_and_rejects_blank_text() -> None:
    """Avoid loading a model for no texts and reject meaningless blank inputs."""
    assert embedder.embed_texts([]).shape == (0, 0)

    with pytest.raises(ValueError, match="cannot be empty"):
        embedder.embed_texts(["   "])

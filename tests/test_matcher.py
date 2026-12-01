"""Tests for cosine similarity and candidate ranking."""

import numpy as np
import pytest

from src import matcher


def test_cosine_similarity_handles_direction_and_zero_vectors() -> None:
    """Return one for matching directions and zero when either vector is zero."""
    assert matcher.cosine_similarity(
        np.array([1.0, 0.0]),
        np.array([2.0, 0.0]),
    ) == pytest.approx(1.0)
    assert matcher.cosine_similarity(
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
    ) == 0.0


def test_cosine_similarity_rejects_incompatible_vector_shapes() -> None:
    """Raise a clear error rather than comparing vectors with incompatible shapes."""
    with pytest.raises(ValueError, match="equal length"):
        matcher.cosine_similarity(np.array([1.0]), np.array([1.0, 0.0]))


def test_rank_candidates_sorts_matches_and_keeps_empty_resumes_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank resumes and explain which required skills each candidate has or lacks."""
    vectors = {
        "strong resume Python SQL": np.array([0.9, 0.1]),
        "weak resume SQL": np.array([0.0, 1.0]),
    }

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        """Return deterministic vectors so ranking can be tested without a model."""
        if texts == ["job description needs Python and SQL"]:
            return np.array([[1.0, 0.0]])
        return np.array([vectors[text] for text in texts])

    monkeypatch.setattr(matcher, "embed_texts", fake_embed_texts)

    results = matcher.rank_candidates(
        "job description needs Python and SQL",
        {
            "weak": "weak resume SQL",
            "missing": "   ",
            "strong": "strong resume Python SQL",
        },
    )

    assert [candidate.candidate_id for candidate in results] == [
        "strong",
        "weak",
        "missing",
    ]
    assert results[-1].score == 0.0
    assert results[0].matched_skills == ["Python", "SQL"]
    assert results[0].missing_skills == []
    assert results[1].matched_skills == ["SQL"]
    assert results[1].missing_skills == ["Python"]
    assert results[2].matched_skills == []
    assert results[2].missing_skills == ["Python", "SQL"]


def test_rank_candidates_handles_no_candidates_and_empty_job_description() -> None:
    """Return no scores for no candidates and reject a blank job description."""
    assert matcher.rank_candidates("A job", {}) == []

    with pytest.raises(ValueError, match="Job description cannot be empty"):
        matcher.rank_candidates("  ", {"candidate": "Resume text"})

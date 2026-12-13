"""Tests for policy retrieval, prompt creation, and configured LLM responses."""

from unittest.mock import MagicMock

import pytest

from src import rag_pipeline
from src.chunker import TextChunk
from src.vector_store import ScoredChunk


def test_answer_question_calls_llm_with_context_and_returns_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass retrieved citation context to the configured LLM and return source pages."""
    results = [
        ScoredChunk(
            chunk=TextChunk(
                text="Employees receive 15 days of annual leave.",
                source_document="leave-policy.pdf",
                page_number=2,
            ),
            score=0.82,
        ),
        ScoredChunk(
            chunk=TextChunk(
                text="Unused leave is handled under the carry-over rules.",
                source_document="leave-policy.pdf",
                page_number=2,
            ),
            score=0.76,
        ),
    ]
    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda store, query, top_k: results,
    )
    generated_answer = "Employees receive 15 days [leave-policy.pdf, page 2]."
    generate_text = MagicMock(return_value=generated_answer)
    monkeypatch.setattr(rag_pipeline, "generate_text", generate_text)

    result = rag_pipeline.answer_question("How much leave do employees receive?", MagicMock())

    assert result.answer == generated_answer
    assert len(result.sources) == 1
    assert result.sources[0].source_document == "leave-policy.pdf"
    assert result.sources[0].page_number == 2
    assert "[Source: leave-policy.pdf, Page: 2]" in generate_text.call_args.args[0]


def test_answer_question_returns_no_match_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid generation when retrieval returns no relevant policy chunks."""
    monkeypatch.setattr(rag_pipeline, "search_vector_store", lambda *args, **kwargs: [])
    generate_text = MagicMock()
    monkeypatch.setattr(rag_pipeline, "generate_text", generate_text)

    result = rag_pipeline.answer_question("What is the policy?", MagicMock())

    assert "couldn't find relevant information" in result.answer
    assert result.sources == []
    generate_text.assert_not_called()


def test_answer_question_filters_chunks_below_relevance_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return the no-match response when all retrieved scores are too low."""
    low_score_chunk = ScoredChunk(
        chunk=TextChunk("Unrelated content", "other-policy.pdf", 1),
        score=rag_pipeline.MIN_RELEVANCE_SCORE - 0.01,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda *args, **kwargs: [low_score_chunk],
    )
    generate_text = MagicMock()
    monkeypatch.setattr(rag_pipeline, "generate_text", generate_text)

    result = rag_pipeline.answer_question("What is the policy?", MagicMock())

    assert result.sources == []
    generate_text.assert_not_called()


def test_answer_question_rejects_empty_question() -> None:
    """Reject blank questions instead of sending them to retrieval or the LLM."""
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_pipeline.answer_question("  ", MagicMock())


def test_answer_question_adds_citation_if_model_omits_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the returned answer cited even if the model ignores the prompt request."""
    result_chunk = ScoredChunk(
        chunk=TextChunk("Employees receive 15 days of leave.", "leave-policy.pdf", 4),
        score=0.9,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda *args, **kwargs: [result_chunk],
    )
    monkeypatch.setattr(
        rag_pipeline,
        "generate_text",
        lambda prompt: "Employees receive 15 days.",
    )

    result = rag_pipeline.answer_question("How much leave?", MagicMock())

    assert "[leave-policy.pdf, page 4]" in result.answer

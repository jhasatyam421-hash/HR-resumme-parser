"""Tests for policy retrieval, prompt creation, and Ollama responses."""

from unittest.mock import MagicMock

import pytest

from src import rag_pipeline
from src.chunker import TextChunk
from src.vector_store import ScoredChunk


def test_answer_question_calls_ollama_with_context_and_returns_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass retrieved citation context to Ollama and return unique source pages."""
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
    ollama_response = MagicMock()
    ollama_response.json.return_value = {
        "response": "Employees receive 15 days [leave-policy.pdf, page 2]."
    }
    post_request = MagicMock(return_value=ollama_response)
    monkeypatch.setattr(rag_pipeline.requests, "post", post_request)

    result = rag_pipeline.answer_question("How much leave do employees receive?", MagicMock())

    assert result.answer == "Employees receive 15 days [leave-policy.pdf, page 2]."
    assert len(result.sources) == 1
    assert result.sources[0].source_document == "leave-policy.pdf"
    assert result.sources[0].page_number == 2
    ollama_response.raise_for_status.assert_called_once_with()
    request_arguments = post_request.call_args.kwargs
    assert request_arguments["json"]["model"] == rag_pipeline.OLLAMA_MODEL
    assert request_arguments["json"]["stream"] is False
    assert "[Source: leave-policy.pdf, Page: 2]" in request_arguments["json"]["prompt"]


def test_answer_question_returns_no_match_without_calling_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid generation when retrieval returns no relevant policy chunks."""
    monkeypatch.setattr(rag_pipeline, "search_vector_store", lambda *args, **kwargs: [])
    post_request = MagicMock()
    monkeypatch.setattr(rag_pipeline.requests, "post", post_request)

    result = rag_pipeline.answer_question("What is the policy?", MagicMock())

    assert "couldn't find relevant information" in result.answer
    assert result.sources == []
    post_request.assert_not_called()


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
    post_request = MagicMock()
    monkeypatch.setattr(rag_pipeline.requests, "post", post_request)

    result = rag_pipeline.answer_question("What is the policy?", MagicMock())

    assert result.sources == []
    post_request.assert_not_called()


def test_answer_question_rejects_empty_question() -> None:
    """Reject blank questions instead of sending them to retrieval or Ollama."""
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_pipeline.answer_question("  ", MagicMock())


def test_answer_question_surfaces_empty_ollama_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise a clear error if Ollama does not provide answer text."""
    result_chunk = ScoredChunk(
        chunk=TextChunk("Policy context", "policy.pdf", 1),
        score=0.9,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda *args, **kwargs: [result_chunk],
    )
    ollama_response = MagicMock()
    ollama_response.json.return_value = {"response": " "}
    monkeypatch.setattr(rag_pipeline.requests, "post", lambda *args, **kwargs: ollama_response)

    with pytest.raises(RuntimeError, match="Ollama returned an empty"):
        rag_pipeline.answer_question("What is the policy?", MagicMock())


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
    ollama_response = MagicMock()
    ollama_response.json.return_value = {"response": "Employees receive 15 days."}
    monkeypatch.setattr(rag_pipeline.requests, "post", lambda *args, **kwargs: ollama_response)

    result = rag_pipeline.answer_question("How much leave?", MagicMock())

    assert "[leave-policy.pdf, page 4]" in result.answer

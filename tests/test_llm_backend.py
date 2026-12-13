"""Tests for the configurable Ollama and llama.cpp generation backends."""

from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from src import config, llm_backend


def test_generate_text_uses_ollama_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send the prompt and configured model to Ollama and return its text."""
    response = MagicMock()
    response.json.return_value = {"response": "Generated answer"}
    post_request = MagicMock(return_value=response)
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "test-model")
    monkeypatch.setattr(llm_backend.requests, "post", post_request)

    answer = llm_backend.generate_text("Test prompt")

    assert answer == "Generated answer"
    post_request.assert_called_once_with(
        "http://localhost:11434/api/generate",
        json={"model": "test-model", "prompt": "Test prompt", "stream": False},
        timeout=config.OLLAMA_TIMEOUT_SECONDS,
    )
    response.raise_for_status.assert_called_once_with()


def test_generate_text_uses_local_gguf_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Load the selected GGUF file and return the llama.cpp completion."""
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"test model")
    model = MagicMock()
    model.create_completion.return_value = {"choices": [{"text": "Local answer"}]}
    monkeypatch.setattr(config, "LLM_BACKEND", "llama_cpp")
    monkeypatch.setattr(config, "LLAMA_CPP_MODEL_PATH", str(model_file))
    monkeypatch.setattr(llm_backend, "_load_llama_model", lambda path: model)

    answer = llm_backend.generate_text("Test prompt")

    assert answer == "Local answer"
    model.create_completion.assert_called_once_with(
        prompt="Test prompt",
        max_tokens=config.LLAMA_CPP_MAX_TOKENS,
    )


def test_generate_text_reports_missing_gguf_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Raise a useful error when the configured llama.cpp model is absent."""
    monkeypatch.setattr(config, "LLM_BACKEND", "llama_cpp")
    monkeypatch.setattr(config, "LLAMA_CPP_MODEL_PATH", str(tmp_path / "missing.gguf"))

    with pytest.raises(FileNotFoundError, match="was not found"):
        llm_backend.generate_text("Test prompt")


def test_load_llama_model_uses_configured_context_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pass the selected GGUF path and configured context size to llama.cpp."""
    fake_module = ModuleType("llama_cpp")
    llama_factory = MagicMock(return_value=MagicMock())
    setattr(fake_module, "Llama", llama_factory)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    llm_backend._load_llama_model.cache_clear()
    model_path = str(tmp_path / "model.gguf")

    try:
        model = llm_backend._load_llama_model(model_path)
    finally:
        llm_backend._load_llama_model.cache_clear()

    assert model is llama_factory.return_value
    llama_factory.assert_called_once_with(
        model_path=model_path,
        n_ctx=config.LLAMA_CPP_CONTEXT_SIZE,
    )


def test_generate_text_rejects_unknown_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explain valid options if the backend configuration is unsupported."""
    monkeypatch.setattr(config, "LLM_BACKEND", "unknown")

    with pytest.raises(ValueError, match="ollama.*llama_cpp"):
        llm_backend.generate_text("Test prompt")


def test_generate_text_rejects_blank_prompt() -> None:
    """Reject blank prompts before contacting or loading a backend."""
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm_backend.generate_text("  ")


def test_generate_text_rejects_empty_ollama_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise a clear error if Ollama does not provide answer text."""
    response = MagicMock()
    response.json.return_value = {"response": " "}
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(llm_backend.requests, "post", lambda *args, **kwargs: response)

    with pytest.raises(RuntimeError, match="Ollama returned an empty"):
        llm_backend.generate_text("Test prompt")

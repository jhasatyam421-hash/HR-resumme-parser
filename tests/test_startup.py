"""Tests for local dependency diagnostics and application file logging."""

import logging
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from src import config, startup


def test_configure_logging_writes_to_the_configured_user_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Create a file handler at the configured per-user log path."""
    log_path = tmp_path / "HRAssistant" / "app.log"
    monkeypatch.setattr(config, "LOG_FILE", log_path)
    logger = logging.getLogger("hr_assistant")
    previous_handlers = set(logger.handlers)

    configured_logger = startup.configure_logging()
    configured_logger.info("startup logging test")
    for handler in configured_logger.handlers:
        handler.flush()

    assert log_path.is_file()
    assert "startup logging test" in log_path.read_text(encoding="utf-8")

    for handler in list(logger.handlers):
        if handler not in previous_handlers:
            logger.removeHandler(handler)
            handler.close()


def test_check_first_run_dependencies_reports_all_issues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return all model and backend issues instead of stopping at the first one."""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(
        startup,
        "_check_embedding_model",
        lambda: "Embedding model is missing.",
    )
    monkeypatch.setattr(
        startup,
        "_check_spacy_model",
        lambda: "spaCy model is missing.",
    )
    monkeypatch.setattr(
        startup,
        "_check_ollama_backend",
        lambda: "Ollama model is missing.",
    )

    assert startup.check_first_run_dependencies() == [
        "Embedding model is missing.",
        "spaCy model is missing.",
        "Ollama model is missing.",
    ]


def test_unknown_backend_does_not_skip_model_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report unknown backend configuration alongside missing local models."""
    monkeypatch.setattr(config, "LLM_BACKEND", "unknown")
    monkeypatch.setattr(startup, "_check_embedding_model", lambda: "Embedding missing.")
    monkeypatch.setattr(startup, "_check_spacy_model", lambda: None)

    issues = startup.check_first_run_dependencies()

    assert issues == [
        "Unsupported LLM backend 'unknown'. Choose 'ollama' or 'llama_cpp' in src/config.py.",
        "Embedding missing.",
    ]


def test_embedding_check_requires_local_model_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request local-only loading and report the model identifier on failure."""
    fake_module = ModuleType("sentence_transformers")
    sentence_transformer = MagicMock(side_effect=OSError("model files missing"))
    setattr(fake_module, "SentenceTransformer", sentence_transformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "test-model")

    issue = startup._check_embedding_model()

    assert issue is not None
    assert "test-model" in issue
    sentence_transformer.assert_called_once_with("test-model", local_files_only=True)


def test_ollama_check_reports_missing_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explain how to install the configured model when Ollama lacks it."""
    response = MagicMock()
    response.json.return_value = {"models": [{"name": "another-model"}]}
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr(startup.requests, "get", lambda *args, **kwargs: response)

    issue = startup._check_ollama_backend()

    assert issue is not None
    assert "qwen2.5:3b" in issue
    assert "ollama pull qwen2.5:3b" in issue


def test_llama_cpp_check_reports_missing_gguf_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Report the exact configured GGUF path when the model file is absent."""
    monkeypatch.setattr(config, "LLAMA_CPP_MODEL_PATH", tmp_path / "missing.gguf")
    monkeypatch.setattr(startup.importlib, "import_module", lambda name: object())

    issue = startup._check_llama_cpp_backend()

    assert issue is not None
    assert "missing.gguf" in issue


def test_llama_cpp_check_reports_both_missing_runtime_and_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Report both a missing llama.cpp package and configured GGUF file."""
    monkeypatch.setattr(config, "LLAMA_CPP_MODEL_PATH", tmp_path / "missing.gguf")

    def missing_module(name: str) -> object:
        """Simulate an unavailable llama.cpp package."""
        raise ImportError("package not installed")

    monkeypatch.setattr(startup.importlib, "import_module", missing_module)

    issue = startup._check_llama_cpp_backend()

    assert issue is not None
    assert "llama-cpp-python package is unavailable" in issue
    assert "missing.gguf" in issue

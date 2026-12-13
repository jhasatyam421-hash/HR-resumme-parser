"""Check local runtime dependencies and configure per-user file logging."""

import importlib
import logging
from pathlib import Path

import requests

from . import config


def configure_logging() -> logging.Logger:
    """Create the per-user log file handler without adding duplicate handlers."""
    log_path = Path(config.LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("hr_assistant")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    resolved_log_path = log_path.resolve()
    for handler in logger.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == resolved_log_path
        ):
            return logger

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(file_handler)
    return logger


def _check_embedding_model() -> str | None:
    """Check that the configured sentence-transformer model is available locally."""
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(config.EMBEDDING_MODEL, local_files_only=True)
    except Exception as error:
        return (
            f"Embedding model '{config.EMBEDDING_MODEL}' is unavailable locally: "
            f"{error}. Include or cache this model before running the app."
        )
    return None


def _check_spacy_model() -> str | None:
    """Check that the configured spaCy model can be loaded."""
    try:
        import spacy

        spacy.load(config.SPACY_MODEL)
    except Exception as error:
        return (
            f"spaCy model '{config.SPACY_MODEL}' is unavailable: {error}. "
            f"Include the model or install it with: "
            f"python -m spacy download {config.SPACY_MODEL}"
        )
    return None


def _check_ollama_backend() -> str | None:
    """Check the local Ollama endpoint and configured model availability."""
    try:
        response = requests.get(
            f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/tags",
            timeout=3,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        return (
            f"Ollama is unavailable at '{config.OLLAMA_BASE_URL}': {error}. "
            "Start Ollama locally and ensure its service is reachable."
        )

    try:
        payload = response.json()
    except ValueError as error:
        return f"Ollama returned an invalid model list: {error}"

    models = payload.get("models") if isinstance(payload, dict) else None
    model_names = {
        model_name
        for model in models or []
        if isinstance(model, dict)
        for model_name in (model.get("name"), model.get("model"))
        if isinstance(model_name, str)
    }
    if config.OLLAMA_MODEL not in model_names:
        return (
            f"Ollama model '{config.OLLAMA_MODEL}' is missing. "
            f"Install it with: ollama pull {config.OLLAMA_MODEL}"
        )
    return None


def _check_llama_cpp_backend() -> str | None:
    """Check that llama-cpp-python and its configured GGUF model are available."""
    issues: list[str] = []
    try:
        importlib.import_module("llama_cpp")
    except (ImportError, OSError) as error:
        issues.append(
            "The llama-cpp-python package is unavailable: "
            f"{error}. Install the package to use the 'llama_cpp' backend."
        )

    model_path = Path(config.LLAMA_CPP_MODEL_PATH)
    if not model_path.is_file():
        issues.append(
            f"llama.cpp model file '{model_path}' is missing. "
            "Set LLAMA_CPP_MODEL_PATH to an available GGUF file."
        )
    return "\n".join(issues) or None


def check_first_run_dependencies() -> list[str]:
    """Return actionable messages for unavailable models or the selected LLM backend."""
    backend_issue: str | None = None
    if config.LLM_BACKEND == "ollama":
        backend_check = _check_ollama_backend
    elif config.LLM_BACKEND == "llama_cpp":
        backend_check = _check_llama_cpp_backend
    else:
        backend_check = None
        backend_issue = (
            f"Unsupported LLM backend '{config.LLM_BACKEND}'. "
            "Choose 'ollama' or 'llama_cpp' in src/config.py."
        )

    issues: list[str] = []
    checks = [_check_embedding_model, _check_spacy_model]
    if backend_check is not None:
        checks.append(backend_check)
    if backend_issue:
        issues.append(backend_issue)

    for check in checks:
        issue = check()
        if issue:
            issues.append(issue)
    return issues

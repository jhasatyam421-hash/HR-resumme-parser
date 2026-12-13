"""Generate text with the configured local LLM backend."""

from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast

import requests

from . import config


class _LlamaModel(Protocol):
    """Describe the llama.cpp completion interface used by this module."""

    def create_completion(
        self,
        *,
        prompt: str,
        max_tokens: int,
    ) -> dict[str, object]:
        """Return a completion response for the given prompt."""


@lru_cache(maxsize=1)
def _load_llama_model(model_path: str) -> _LlamaModel:
    """Load and cache the configured GGUF model on first use."""
    try:
        from llama_cpp import Llama
    except ImportError as error:
        raise RuntimeError(
            "The llama-cpp-python package is missing. Install it to use the "
            "'llama_cpp' backend."
        ) from error

    return cast(
        _LlamaModel,
        Llama(
            model_path=model_path,
            n_ctx=config.LLAMA_CPP_CONTEXT_SIZE,
        ),
    )


def _generate_with_ollama(prompt: str) -> str:
    """Send a non-streaming generation request to the configured Ollama server."""
    response = requests.post(
        f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        json={
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=config.OLLAMA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    answer = payload.get("response") if isinstance(payload, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty or invalid response.")
    return answer.strip()


def _generate_with_llama_cpp(prompt: str) -> str:
    """Generate a completion using a local GGUF model and llama.cpp."""
    model_path = Path(config.LLAMA_CPP_MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"llama.cpp model file '{model_path}' was not found. Set "
            "LLAMA_CPP_MODEL_PATH to a local GGUF model file."
        )

    response = _load_llama_model(str(model_path)).create_completion(
        prompt=prompt,
        max_tokens=config.LLAMA_CPP_MAX_TOKENS,
    )
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    answer = choice.get("text") if isinstance(choice, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("llama.cpp returned an empty or invalid response.")
    return answer.strip()


def generate_text(prompt: str) -> str:
    """Generate text using the backend selected in the project configuration."""
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if config.LLM_BACKEND == "ollama":
        return _generate_with_ollama(prompt)
    if config.LLM_BACKEND == "llama_cpp":
        return _generate_with_llama_cpp(prompt)
    raise ValueError(
        f"Unsupported LLM backend '{config.LLM_BACKEND}'. "
        "Choose 'ollama' or 'llama_cpp'."
    )

"""Model-name to provider configuration mapping."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / "template.env")


@dataclass(frozen=True)
class ModelBackend:
    """Environment variables used by one OpenAI-compatible model backend."""

    base_url_env: str
    api_key_env: str


MODEL_BACKENDS = {
    "glm": ModelBackend("MINE_BASE_URL", "MINE_API_KEYS"),
    "qwen": ModelBackend("QWEN_BASE_URL", "QWEN_API_KEY"),
    "gemini": ModelBackend("GEMINI_BASE_URL", "GEMINI_API_KEY"),
    "deepseek": ModelBackend("DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY"),
    "kimi": ModelBackend("KIMI_BASE_URL", "KIMI_API_KEY"),
    "gpt": ModelBackend("OPENAI_BASE_URL", "OPENAI_API_KEY"),
}


def get_model_backend(model_name: str) -> ModelBackend:
    """Return the backend configuration selected by a model name."""

    model_name = model_name.lower()
    for prefix, backend in MODEL_BACKENDS.items():
        if model_name.startswith(prefix):
            return backend
    raise ValueError(f"Unsupported model: {model_name}")


def get_client_config(model_name: str) -> dict[str, str]:
    """Return the API key and endpoint for an OpenAI-compatible client."""

    backend = get_model_backend(model_name)
    return {
        "api_key": os.getenv(backend.api_key_env, ""),
        "base_url": os.getenv(backend.base_url_env, ""),
    }

"""Centralized model names used by the project."""


MODEL_NAMES = {
    "glm": "glm-4.6v",
    "qwen": "qwen-plus",
    "gemini": "gemini-2.5-flash",
    "deepseek": "deepseek-v3.2",
    "kimi": "kimi-k2-0905-preview",
    "gpt": "gpt-5-mini",
}

# Change this value to switch the default model used by experiment entrypoints.
DEFAULT_MODEL_NAME = MODEL_NAMES["qwen"]


def get_model_name(provider: str) -> str:
    """Return the configured model name for a provider."""

    try:
        return MODEL_NAMES[provider]
    except KeyError as error:
        raise ValueError(f"Unsupported provider: {provider}") from error

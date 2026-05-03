"""Factory: pick provider based on config or per-agent override.

This is what enables the cost-quality router pattern: cheap models for low-stakes
agents (style), strong models for high-stakes ones (security).
"""
from src.providers.base import LLMProvider
from src.providers.anthropic_provider import AnthropicProvider
from src.providers.groq_provider import GroqProvider
from src.providers.gemini_provider import GeminiProvider
from src.providers.ollama_provider import OllamaProvider
from src.config import settings


# Default model for each provider
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5-20250929",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.0-flash",
    "ollama": "qwen2.5-coder:7b",
}


def get_provider(provider_name: str | None = None, model: str | None = None) -> LLMProvider:
    """Return an LLMProvider instance.

    Resolution order for provider_name:
    1. Explicit argument (used by per-agent overrides)
    2. settings.llm_provider (env var LLM_PROVIDER)
    3. Falls back to "anthropic"
    """
    name = (provider_name or settings.llm_provider or "anthropic").lower()
    chosen_model = model or DEFAULT_MODELS.get(name)

    if name == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set in .env")
        return AnthropicProvider(settings.anthropic_api_key, chosen_model)

    if name == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY not set in .env. Get one free at https://console.groq.com/keys")
        return GroqProvider(settings.groq_api_key, chosen_model)

    if name == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY not set in .env. Get one free at https://aistudio.google.com/apikey")
        return GeminiProvider(settings.gemini_api_key, chosen_model)

    if name == "ollama":
        return OllamaProvider(chosen_model, settings.ollama_base_url)

    raise ValueError(
        f"Unknown provider: {name}. "
        f"Available: anthropic, groq, gemini, ollama"
    )

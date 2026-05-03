"""Tests for the provider abstraction layer."""
import pytest
from unittest.mock import patch
from src.providers.base import LLMResponse


def test_llm_response_defaults():
    r = LLMResponse(text="hello")
    assert r.text == "hello"
    assert r.input_tokens == 0
    assert r.cost_usd == 0.0


def test_get_provider_unknown_raises():
    from src.providers.factory import get_provider
    with pytest.raises(ValueError, match="Unknown provider"):
        get_provider("not-a-real-provider")


def test_get_provider_anthropic_requires_key():
    from src.providers.factory import get_provider
    from src import config
    with patch.object(config.settings, "anthropic_api_key", ""):
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            get_provider("anthropic")


def test_get_provider_groq_requires_key():
    from src.providers.factory import get_provider
    from src import config
    with patch.object(config.settings, "groq_api_key", ""):
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            get_provider("groq")


def test_get_provider_ollama_no_key_needed():
    from src.providers.factory import get_provider
    # Ollama should instantiate even without any keys
    provider = get_provider("ollama")
    assert provider.name == "ollama"


def test_get_provider_default_models():
    """Each provider should pick a sensible default model."""
    from src.providers.factory import DEFAULT_MODELS
    assert "anthropic" in DEFAULT_MODELS
    assert "groq" in DEFAULT_MODELS
    assert "gemini" in DEFAULT_MODELS
    assert "ollama" in DEFAULT_MODELS
    # Default Groq should be a real Llama model
    assert "llama" in DEFAULT_MODELS["groq"].lower()


def test_get_provider_custom_model():
    from src.providers.factory import get_provider
    provider = get_provider("ollama", model="custom-model:latest")
    assert provider.model == "custom-model:latest"

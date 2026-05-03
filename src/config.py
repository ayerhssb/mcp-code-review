"""Configuration loaded from environment variables."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provider selection — one of: anthropic, groq, gemini, ollama
    llm_provider: str = "anthropic"

    # API keys for each provider (only the one you use needs to be set)
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    gemini_api_key: str = ""

    # Ollama (local, no key needed)
    ollama_base_url: str = "http://localhost:11434"

    # Optional: per-agent provider override (cost-quality routing)
    # Example: SECURITY_PROVIDER=anthropic STYLE_PROVIDER=groq
    security_provider: str = ""
    performance_provider: str = ""
    style_provider: str = ""
    critic_provider: str = ""

    # Optional: per-agent model override
    security_model: str = ""
    performance_model: str = ""
    style_model: str = ""
    critic_model: str = ""

    # Other settings
    github_token: str = ""
    max_tokens: int = 4096
    enable_critic: bool = True
    parallel_agents: bool = False  # Set to True on paid tiers; False is safer on free tiers
    log_level: str = "INFO"

    # Legacy field — kept for backward compat with v2 code that references settings.claude_model
    claude_model: str = "claude-sonnet-4-5-20250929"


settings = Settings()

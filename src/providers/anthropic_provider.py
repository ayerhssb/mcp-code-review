"""Anthropic Claude provider with prompt caching support."""
from anthropic import AsyncAnthropic
from src.providers.base import LLMProvider, LLMResponse


# Pricing per 1M tokens (Claude Sonnet 4.5)
PRICE = {
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00, "cache_read": 0.30, "cache_write": 3.75},
    "claude-opus-4-5-20251029": {"input": 15.00, "output": 75.00, "cache_read": 1.50, "cache_write": 18.75},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00, "cache_read": 0.10, "cache_write": 1.25},
}


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    supports_caching = True

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5-20250929"):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.pricing = PRICE.get(model, {"input": 3.00, "output": 15.00, "cache_read": 0.30, "cache_write": 3.75})

    async def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=[{
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user}],
        )

        usage = response.usage
        input_tok = getattr(usage, "input_tokens", 0)
        output_tok = getattr(usage, "output_tokens", 0)
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0

        cost = (
            (input_tok / 1_000_000) * self.pricing["input"]
            + (cache_read / 1_000_000) * self.pricing["cache_read"]
            + (cache_write / 1_000_000) * self.pricing["cache_write"]
            + (output_tok / 1_000_000) * self.pricing["output"]
        )

        return LLMResponse(
            text=response.content[0].text,
            input_tokens=input_tok,
            output_tokens=output_tok,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_usd=round(cost, 6),
            provider=self.name,
            model=self.model,
        )

"""Groq provider — fast inference, generous free tier.

Get a free API key: https://console.groq.com/keys
Models: llama-3.3-70b-versatile (recommended), llama-3.1-8b-instant, mixtral-8x7b-32768
Free tier: 14,400 requests/day on most models.

Includes retry-with-exponential-backoff for 429 rate limit errors,
which can hit on free tier when running multiple agents back-to-back.
"""
import asyncio
import logging
import httpx
from src.providers.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class GroqProvider(LLMProvider):
    name = "groq"
    supports_caching = False

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.groq.com/openai/v1"

    async def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        """Call Groq with retry + exponential backoff on 429s."""
        max_retries = 5
        base_delay = 5.0  # seconds

        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={
                            "model": self.model,
                            "messages": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": user},
                            ],
                            "max_tokens": max_tokens,
                            "response_format": {"type": "json_object"},
                        },
                    )

                # Handle rate limit specifically
                if response.status_code == 429:
                    # Groq sends a Retry-After header — use it if available
                    retry_after = response.headers.get("retry-after")
                    if retry_after:
                        try:
                            wait = float(retry_after)
                        except ValueError:
                            wait = base_delay * (2 ** attempt)
                    else:
                        wait = base_delay * (2 ** attempt)

                    logger.warning(
                        f"Groq rate limit hit (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {wait:.1f}s before retry..."
                    )
                    await asyncio.sleep(wait)
                    continue

                response.raise_for_status()
                data = response.json()
                break  # Success, exit retry loop

            except httpx.HTTPStatusError as e:
                if attempt == max_retries - 1:
                    raise
                # For non-429 errors, retry with shorter backoff
                wait = base_delay * (1.5 ** attempt)
                logger.warning(f"Groq error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait:.1f}s...")
                await asyncio.sleep(wait)
        else:
            raise RuntimeError(f"Groq request failed after {max_retries} retries")

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})

        return LLMResponse(
            text=text,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            cost_usd=0.0,
            provider=self.name,
            model=self.model,
        )
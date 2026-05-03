"""Google Gemini provider — free tier 1500 req/day.

Get a free API key: https://aistudio.google.com/apikey
Models: gemini-2.0-flash, gemini-2.5-flash, gemini-2.5-pro
Free tier: 15 RPM, 1500 RPD on flash models.
"""
import json
import httpx
from src.providers.base import LLMProvider, LLMResponse


class GeminiProvider(LLMProvider):
    name = "gemini"
    supports_caching = False  # Gemini has caching but uses different API

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    async def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        # Gemini puts system in systemInstruction, user goes in contents
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                params={"key": self.api_key},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # Extract text from Gemini's response structure
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text = json.dumps({"findings": [], "summary": "Gemini returned no content"})

        usage = data.get("usageMetadata", {})

        return LLMResponse(
            text=text,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
            cost_usd=0.0,  # Free tier
            provider=self.name,
            model=self.model,
        )

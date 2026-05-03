"""Ollama provider — runs models locally on your machine. 100% free, 100% private.

Setup:
1. Install Ollama: https://ollama.com/download
2. Pull a model: `ollama pull llama3.1:8b` (or `qwen2.5-coder:7b` — better for code)
3. Ollama runs on http://localhost:11434 by default
"""
import json
import httpx
from src.providers.base import LLMProvider, LLMResponse


class OllamaProvider(LLMProvider):
    name = "ollama"
    supports_caching = False

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url

    async def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        async with httpx.AsyncClient(timeout=300.0) as client:  # local can be slow
            response = await client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "format": "json",  # Force JSON output
                    "options": {"num_predict": max_tokens},
                },
            )
            response.raise_for_status()
            data = response.json()

        text = data.get("message", {}).get("content", "")

        return LLMResponse(
            text=text,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            cost_usd=0.0,  # Local — free
            provider=self.name,
            model=self.model,
        )

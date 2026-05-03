"""Base class for review agents — provider-agnostic.

Subclasses define `name` and `system_prompt`. They get a provider injected
based on either the global setting or a per-agent override.
"""
import json
import logging
import time
from src.config import settings
from src.models import AgentReport, Finding
from src.providers import LLMProvider, get_provider

logger = logging.getLogger(__name__)


class BaseAgent:
    name: str = "base"
    system_prompt: str = ""

    def __init__(self, provider: LLMProvider | None = None):
        """If `provider` is None, look up per-agent override, else use global default."""
        if provider is None:
            # Per-agent overrides allow cost-quality routing
            override_provider = getattr(settings, f"{self.name}_provider", "") or None
            override_model = getattr(settings, f"{self.name}_model", "") or None
            provider = get_provider(override_provider, override_model)
        self.provider = provider

    def _build_user_message(self, diff: str, context: str = "") -> str:
        return f"""Review the following code diff. Return your findings as a JSON object with this exact schema:

{{
  "findings": [
    {{
      "category": "security" | "performance" | "style" | "correctness",
      "severity": "critical" | "high" | "medium" | "low" | "info",
      "file_path": "path/to/file.py",
      "line_start": <int or null>,
      "line_end": <int or null>,
      "title": "short title",
      "description": "what's wrong and why",
      "suggestion": "concrete fix",
      "confidence": <float 0.0-1.0>
    }}
  ],
  "summary": "one-paragraph overall assessment"
}}

Rules:
- Return ONLY valid JSON, no markdown fences, no preamble.
- Empty findings list is OK if you find nothing in your area.
- Be precise about line numbers when possible.
- Don't invent issues. Only report real problems within your specialty.

{context}

DIFF:
```
{diff}
```
"""

    @staticmethod
    def _strip_fences(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
        return text.strip()

    async def review(self, diff: str, context: str = "") -> AgentReport:
        start = time.time()
        try:
            response = await self.provider.complete(
                system=self.system_prompt,
                user=self._build_user_message(diff, context),
                max_tokens=settings.max_tokens,
            )

            text = self._strip_fences(response.text)
            data = json.loads(text)
            findings = [Finding(**f) for f in data.get("findings", [])]

            return AgentReport(
                agent_name=self.name,
                findings=findings,
                summary=data.get("summary", ""),
                latency_sec=round(time.time() - start, 2),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cache_read_tokens=response.cache_read_tokens,
                cache_write_tokens=response.cache_write_tokens,
                cost_usd=response.cost_usd,
                provider=response.provider,
                model=response.model,
            )

        except json.JSONDecodeError as e:
            logger.error(f"{self.name} returned invalid JSON: {e}")
            return AgentReport(
                agent_name=self.name,
                error=f"JSON parse error: {e}",
                latency_sec=round(time.time() - start, 2),
            )
        except Exception as e:
            logger.exception(f"{self.name} agent failed")
            return AgentReport(
                agent_name=self.name,
                error=str(e),
                latency_sec=round(time.time() - start, 2),
            )

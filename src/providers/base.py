"""LLM provider abstraction. Each provider implements the same interface
so agents don't care which model is behind them."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Normalized response across all providers."""
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    provider: str = ""
    model: str = ""


class LLMProvider(ABC):
    """Interface every provider implements.

    To add a new provider:
    1. Create src/providers/myprovider.py
    2. Subclass LLMProvider and implement complete()
    3. Register it in src/providers/factory.py
    """

    name: str = "base"
    supports_caching: bool = False

    @abstractmethod
    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Send system + user message, return the model's text response.

        Implementations must:
        - Return a string in LLMResponse.text (no fences, no preamble)
        - Fill in token counts when the API exposes them (else 0)
        - Calculate cost_usd based on the provider's pricing
        """
        ...

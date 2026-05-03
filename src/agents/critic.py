"""Critic agent: judges and consolidates findings — provider-agnostic."""
import json
import logging
import time
from src.agents.base import BaseAgent
from src.config import settings
from src.models import AgentReport, Finding, CriticVerdict
from src.providers import LLMProvider, get_provider

logger = logging.getLogger(__name__)


CRITIC_SYSTEM = """You are a principal engineer acting as a final reviewer with VERY HIGH STANDARDS. Three specialist agents have submitted findings on a code diff. Most of their findings are likely noise. Your job is to ruthlessly filter to ONLY the most important issues.

DEFAULT TO DROPPING. Only keep a finding if ALL of these are true:
1. It describes a real, concrete bug or vulnerability (not a "could be improved" suggestion)
2. The severity is genuinely accurate — most "high" findings are actually "medium" or "low"
3. A senior engineer would absolutely flag this in a real PR review
4. It's not a duplicate of another finding (mark duplicates as drop)
5. It's not a stylistic preference disguised as a real issue

DROP THESE AGGRESSIVELY:
- "Missing type hints" unless the file is a strictly-typed codebase
- "Magic numbers" unless they're cryptographically or financially significant
- Naming convention complaints
- "Could be more readable" suggestions
- Generic security warnings without a clear attack vector
- Performance concerns without realistic load implications
- Anything where the agent's confidence is below 0.7

DOWNGRADE THESE:
- "Critical" issues that are theoretical → "high" or "medium"
- "High" issues that aren't exploitable in practice → "medium" or "low"

Return JSON only:
{
  "verdicts": [
    {
      "finding_index": <int>,
      "keep": <bool>,
      "revised_severity": "critical" | "high" | "medium" | "low" | "info" | null,
      "reasoning": "one sentence — be specific"
    }
  ],
  "overall_assessment": "approve" | "request_changes" | "comment",
  "summary": "2-3 sentence summary focusing on what actually matters"
}

Remember: false positives erode trust. Drop liberally. When in doubt, DROP."""

class CriticAgent(BaseAgent):
    name = "critic"
    system_prompt = CRITIC_SYSTEM

    def __init__(self, provider: LLMProvider | None = None):
        super().__init__(provider)

    async def critique(
        self, findings: list[Finding], diff: str
    ) -> tuple[list[Finding], str, str, AgentReport]:
        start = time.time()

        if not findings:
            return [], "approve", "No issues found by reviewer agents.", AgentReport(
                agent_name=self.name,
                summary="No findings to critique.",
                latency_sec=round(time.time() - start, 2),
            )

        findings_text = "\n\n".join(
            f"[{i}] category={f.category.value} severity={f.severity.value} "
            f"file={f.file_path} lines={f.line_start}-{f.line_end}\n"
            f"    title: {f.title}\n"
            f"    description: {f.description}\n"
            f"    suggestion: {f.suggestion}\n"
            f"    confidence: {f.confidence}"
            for i, f in enumerate(findings)
        )

        user_msg = f"""DIFF UNDER REVIEW:
```
{diff}
```

FINDINGS FROM SPECIALIST AGENTS:
{findings_text}

Now apply your judgment and return the JSON verdict."""

        try:
            response = await self.provider.complete(
                system=self.system_prompt,
                user=user_msg,
                max_tokens=settings.max_tokens,
            )

            text = self._strip_fences(response.text)
            data = json.loads(text)
            verdicts = [CriticVerdict(**v) for v in data.get("verdicts", [])]

            filtered: list[Finding] = []
            for verdict in verdicts:
                if not verdict.keep:
                    continue
                if 0 <= verdict.finding_index < len(findings):
                    finding = findings[verdict.finding_index].model_copy()
                    if verdict.revised_severity:
                        finding.severity = verdict.revised_severity
                    filtered.append(finding)

            report = AgentReport(
                agent_name=self.name,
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

            return filtered, data.get("overall_assessment", "comment"), data.get("summary", ""), report

        except Exception as e:
            logger.exception("Critic failed; passing through findings unchanged")
            return findings, "comment", f"Critic agent failed: {e}", AgentReport(
                agent_name=self.name,
                error=str(e),
                latency_sec=round(time.time() - start, 2),
            )

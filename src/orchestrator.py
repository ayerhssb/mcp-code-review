"""Orchestrator: parallel agent execution + critic loop + metrics aggregation."""
import asyncio
import logging
import time

from src.agents import SecurityAgent, PerformanceAgent, StyleAgent, CriticAgent
from src.config import settings
from src.models import AgentReport, FinalReview, ReviewRequest
from src.tools.github_tools import (
    parse_pr_url,
    fetch_pr_diff,
    fetch_pr_metadata,
)

logger = logging.getLogger(__name__)


class Orchestrator:
    """Runs all agents in parallel, then runs the critic to consolidate."""

    def __init__(self):
        # Each agent picks its provider via the per-agent override mechanism
        # (see BaseAgent.__init__). This enables cost-quality routing.
        self.security = SecurityAgent()
        self.performance = PerformanceAgent()
        self.style = StyleAgent()
        self.critic = CriticAgent()

    async def review(self, request: ReviewRequest) -> FinalReview:
        start = time.time()

        diff, pr_id = await self._resolve_diff(request)

        if not diff or not diff.strip():
            return FinalReview(
                pr_identifier=pr_id,
                overall_assessment="comment",
                summary="No diff content to review.",
                findings=[],
                agent_reports=[],
                stats={"elapsed_sec": round(time.time() - start, 2)},
            )

        # logger.info(f"Running 3 reviewer agents in parallel for {pr_id}")
        # reports: list[AgentReport] = await asyncio.gather(
        #     self.security.review(diff),
        #     self.performance.review(diff),
        #     self.style.review(diff),
        # )

        logger.info(f"Running 3 reviewer agents (sequenced for free-tier rate limits) for {pr_id}")
        # On free tiers (Groq, Gemini), parallel calls can trip per-minute rate limits.
        # We sequence the calls instead. Slower (3x) but reliable. Set PARALLEL_AGENTS=true
        # in .env to use parallel mode (recommended for paid tiers).
        if settings.parallel_agents:
            reports: list[AgentReport] = await asyncio.gather(
                self.security.review(diff),
                self.performance.review(diff),
                self.style.review(diff),
            )
        else:
            reports = []
            for agent in [self.security, self.performance, self.style]:
                reports.append(await agent.review(diff))
                await asyncio.sleep(3)  # Spacing helps with strict rate limits

        all_findings = []
        for report in reports:
            all_findings.extend(report.findings)

        logger.info(
            f"Collected {len(all_findings)} raw findings "
            f"(security={len(reports[0].findings)} via {reports[0].provider}, "
            f"performance={len(reports[1].findings)} via {reports[1].provider}, "
            f"style={len(reports[2].findings)} via {reports[2].provider})"
        )

        if settings.enable_critic and all_findings:
            logger.info("Running critic agent")
            final_findings, assessment, summary, critic_report = await self.critic.critique(
                all_findings, diff
            )
            reports.append(critic_report)
        else:
            final_findings = all_findings
            assessment = self._infer_assessment(all_findings)
            summary = self._build_basic_summary(reports)

        elapsed = round(time.time() - start, 2)

        # Aggregate metrics
        total_cost = sum(r.cost_usd for r in reports)
        total_input_tokens = sum(r.input_tokens for r in reports)
        total_output_tokens = sum(r.output_tokens for r in reports)
        total_cache_read = sum(r.cache_read_tokens for r in reports)
        total_cache_write = sum(r.cache_write_tokens for r in reports)
        providers_used = sorted({r.provider for r in reports if r.provider})

        logger.info(
            f"Review complete in {elapsed}s — "
            f"{len(all_findings)} raw → {len(final_findings)} after critic — "
            f"${total_cost:.4f}"
        )

        return FinalReview(
            pr_identifier=pr_id,
            overall_assessment=assessment,
            summary=summary,
            findings=final_findings,
            agent_reports=reports,
            stats={
                "elapsed_sec": elapsed,
                "raw_findings": len(all_findings),
                "final_findings": len(final_findings),
                "dropped_by_critic": len(all_findings) - len(final_findings),
                "total_cost_usd": round(total_cost, 6),
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "cache_read_tokens": total_cache_read,
                "cache_write_tokens": total_cache_write,
                "providers_used": providers_used,
            },
        )

    async def _resolve_diff(self, request: ReviewRequest) -> tuple[str, str]:
        if request.pr_url:
            owner, repo, pr_number = parse_pr_url(request.pr_url)
            metadata = await fetch_pr_metadata(owner, repo, pr_number)
            diff = await fetch_pr_diff(owner, repo, pr_number)
            return diff, f"{owner}/{repo}#{pr_number} - {metadata.get('title', '')}"

        if request.diff:
            return request.diff, "diff-input"

        if request.files:
            parts = []
            for filename, content in request.files.items():
                parts.append(f"--- /dev/null\n+++ b/{filename}\n")
                for line in content.split("\n"):
                    parts.append(f"+{line}\n")
            return "".join(parts), "files-input"

        raise ValueError("Request must contain pr_url, diff, or files")

    @staticmethod
    def _infer_assessment(findings) -> str:
        if any(f.severity.value in ("critical", "high") for f in findings):
            return "request_changes"
        if findings:
            return "comment"
        return "approve"

    @staticmethod
    def _build_basic_summary(reports: list[AgentReport]) -> str:
        parts = []
        for r in reports:
            if r.summary:
                parts.append(f"**{r.agent_name}**: {r.summary}")
        return "\n\n".join(parts) if parts else "No issues found."

"""Tests for orchestrator using mocked providers (no real API calls)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.models import ReviewRequest, AgentReport, Finding


def make_finding(category="security", severity="high", title="test issue"):
    return Finding(
        category=category,
        severity=severity,
        file_path="a.py",
        line_start=1,
        title=title,
        description="d",
        suggestion="s",
    )


def _make_mock_provider():
    """Create a fake LLMProvider that returns canned responses."""
    mock = MagicMock()
    mock.complete = AsyncMock()
    return mock


@pytest.mark.asyncio
async def test_orchestrator_with_diff_input():
    """Orchestrator should resolve diff input and run all agents."""
    # Patch get_provider to return a mock so no real API call happens during init
    with patch("src.agents.base.get_provider", return_value=_make_mock_provider()):
        from src.orchestrator import Orchestrator
        orch = Orchestrator()

        sec_report = AgentReport(agent_name="security", findings=[make_finding()])
        perf_report = AgentReport(agent_name="performance", findings=[])
        style_report = AgentReport(agent_name="style", findings=[])
        critic_report = AgentReport(agent_name="critic")

        with (
            patch.object(orch.security, "review", new=AsyncMock(return_value=sec_report)),
            patch.object(orch.performance, "review", new=AsyncMock(return_value=perf_report)),
            patch.object(orch.style, "review", new=AsyncMock(return_value=style_report)),
            patch.object(
                orch.critic, "critique",
                new=AsyncMock(return_value=([make_finding()], "request_changes", "summary", critic_report))
            ),
        ):
            review = await orch.review(ReviewRequest(diff="--- a/x\n+++ b/x\n+y"))

        assert review.overall_assessment == "request_changes"
        assert len(review.findings) == 1


@pytest.mark.asyncio
async def test_orchestrator_whitespace_diff():
    """Whitespace-only diff should return early with no findings."""
    with patch("src.agents.base.get_provider", return_value=_make_mock_provider()):
        from src.orchestrator import Orchestrator
        orch = Orchestrator()
        review = await orch.review(ReviewRequest(diff="   \n\n  "))
        assert review.findings == []
        assert review.overall_assessment == "comment"


def test_infer_assessment_critical():
    with patch("src.agents.base.get_provider", return_value=_make_mock_provider()):
        from src.orchestrator import Orchestrator
        findings = [make_finding(severity="critical")]
        assert Orchestrator._infer_assessment(findings) == "request_changes"


def test_infer_assessment_low():
    with patch("src.agents.base.get_provider", return_value=_make_mock_provider()):
        from src.orchestrator import Orchestrator
        findings = [make_finding(severity="low")]
        assert Orchestrator._infer_assessment(findings) == "comment"


def test_infer_assessment_empty():
    with patch("src.agents.base.get_provider", return_value=_make_mock_provider()):
        from src.orchestrator import Orchestrator
        assert Orchestrator._infer_assessment([]) == "approve"

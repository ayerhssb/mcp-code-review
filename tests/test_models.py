"""Tests for Pydantic models."""
import pytest
from src.models import Finding, Severity, Category, AgentReport


def test_finding_with_all_fields():
    f = Finding(
        category=Category.SECURITY,
        severity=Severity.HIGH,
        file_path="src/auth.py",
        line_start=42,
        line_end=42,
        title="SQL injection",
        description="String interpolation in SQL query",
        suggestion="Use parameterized query",
        confidence=0.95,
    )
    assert f.severity == Severity.HIGH
    assert f.confidence == 0.95


def test_finding_string_enum_coercion():
    """Pydantic should accept string values for enum fields."""
    f = Finding(
        category="security",
        severity="high",
        file_path="a.py",
        line_start=1,
        title="t",
        description="d",
        suggestion="s",
    )
    assert f.category == Category.SECURITY


def test_finding_confidence_bounds():
    """Confidence outside 0-1 should fail validation."""
    with pytest.raises(ValueError):
        Finding(
            category="security", severity="low", file_path="a.py",
            title="t", description="d", suggestion="s", confidence=1.5,
        )


def test_agent_report_defaults():
    report = AgentReport(agent_name="test")
    assert report.findings == []
    assert report.error is None
    assert report.input_tokens == 0
    assert report.cost_usd == 0.0


def test_agent_report_with_metrics():
    report = AgentReport(
        agent_name="security",
        findings=[],
        latency_sec=1.23,
        input_tokens=500,
        output_tokens=100,
        cost_usd=0.0024,
    )
    assert report.latency_sec == 1.23
    assert report.input_tokens == 500

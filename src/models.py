"""Pydantic models for structured agent outputs and API contracts."""
from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class Category(str, Enum):
    SECURITY = "security"
    PERFORMANCE = "performance"
    STYLE = "style"
    CORRECTNESS = "correctness"


class Finding(BaseModel):
    category: Category
    severity: Severity
    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    title: str
    description: str
    suggestion: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class AgentReport(BaseModel):
    """Output from a single review agent, with metrics and provenance."""
    agent_name: str
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""
    error: str | None = None

    # Metrics
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    # Provenance: which provider/model produced this
    provider: str = ""
    model: str = ""


class CriticVerdict(BaseModel):
    finding_index: int
    keep: bool
    revised_severity: Severity | None = None
    reasoning: str


class ReviewRequest(BaseModel):
    pr_url: str | None = None
    diff: str | None = None
    files: dict[str, str] | None = None


class FinalReview(BaseModel):
    pr_identifier: str
    overall_assessment: Literal["approve", "request_changes", "comment"]
    summary: str
    findings: list[Finding]
    agent_reports: list[AgentReport]
    stats: dict = Field(default_factory=dict)

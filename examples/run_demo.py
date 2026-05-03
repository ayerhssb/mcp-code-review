"""Run the orchestrator end-to-end on the vulnerable_code example.

Usage:
    python examples/run_demo.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.models import ReviewRequest
from src.orchestrator import Orchestrator

console = Console()


SEVERITY_COLORS = {
    "critical": "bright_red",
    "high": "red",
    "medium": "yellow",
    "low": "blue",
    "info": "white",
}


async def main():
    vulnerable_path = Path(__file__).parent / "vulnerable_code.py"
    code = vulnerable_path.read_text()

    diff_lines = ["--- /dev/null", "+++ b/auth.py"]
    for line in code.split("\n"):
        diff_lines.append(f"+{line}")
    diff = "\n".join(diff_lines)

    console.print(Panel.fit(
        "[bold cyan]Multi-Agent Code Review Demo[/bold cyan]\n"
        "Running 3 specialist agents in parallel + critic consolidation...",
        border_style="cyan",
    ))

    orch = Orchestrator()
    review = await orch.review(ReviewRequest(diff=diff))

    # Stats panel
    console.print()
    stats_table = Table(title="Review Stats", show_header=True, header_style="bold magenta")
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="white")
    for k, v in review.stats.items():
        if k == "total_cost_usd":
            stats_table.add_row(k, f"${v:.6f}")
        else:
            stats_table.add_row(k, str(v))
    console.print(stats_table)

    # Per-agent breakdown WITH metrics
    console.print()
    agents_table = Table(title="Agent Performance", show_header=True, header_style="bold magenta")
    agents_table.add_column("Agent", style="cyan")
    agents_table.add_column("Findings", justify="right")
    agents_table.add_column("Latency", justify="right")
    agents_table.add_column("In Tok", justify="right")
    agents_table.add_column("Out Tok", justify="right")
    agents_table.add_column("Cache R", justify="right", style="green")
    agents_table.add_column("Cost", justify="right")
    agents_table.add_column("Status")
    for r in review.agent_reports:
        status = "[red]ERROR[/red]" if r.error else "[green]OK[/green]"
        agents_table.add_row(
            r.agent_name,
            str(len(r.findings)),
            f"{r.latency_sec}s",
            str(r.input_tokens),
            str(r.output_tokens),
            str(r.cache_read_tokens),
            f"${r.cost_usd:.5f}",
            status,
        )
    console.print(agents_table)

    # Final verdict
    console.print()
    console.print(Panel(
        f"[bold]Overall: {review.overall_assessment.upper()}[/bold]\n\n{review.summary}",
        title="Final Verdict",
        border_style="magenta",
    ))

    # Findings detail
    console.print()
    for i, f in enumerate(review.findings, 1):
        color = SEVERITY_COLORS.get(f.severity.value, "white")
        header = (
            f"[{color}]{f.severity.value.upper()}[/{color}] "
            f"[dim]({f.category.value})[/dim] "
            f"{f.file_path}:{f.line_start or '?'} — {f.title}"
        )
        body = (
            f"{f.description}\n\n"
            f"[bold]Suggestion:[/bold] {f.suggestion}\n"
            f"[dim]Confidence: {f.confidence}[/dim]"
        )
        console.print(Panel(body, title=f"#{i} {header}", border_style=color))


if __name__ == "__main__":
    asyncio.run(main())

"""A/B test: compare metrics WITH critic vs WITHOUT critic.

Usage:
    python evals/compare_critic.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from src.config import settings
from evals.run_eval import run_eval

console = Console()


async def main():
    console.print("\n[bold cyan]═══ Run 1: WITH critic ═══[/bold cyan]")
    settings.enable_critic = True
    metrics_with = await run_eval(no_critic=False, output_path="evals/results/with_critic.json")

    console.print("\n[bold cyan]═══ Run 2: WITHOUT critic ═══[/bold cyan]")
    settings.enable_critic = False
    metrics_without = await run_eval(no_critic=True, output_path="evals/results/without_critic.json")

    # Comparison table
    console.print("\n[bold magenta]═══ A/B Comparison ═══[/bold magenta]")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Metric", style="cyan")
    table.add_column("Without Critic", justify="right")
    table.add_column("With Critic", justify="right")
    table.add_column("Delta", justify="right", style="bold")

    def fmt_delta(a, b, higher_is_better=True):
        d = b - a
        sign = "+" if d > 0 else ""
        color = "green" if (d > 0) == higher_is_better else "red"
        if abs(d) < 0.001:
            return "[dim]~0[/dim]"
        return f"[{color}]{sign}{d:.3f}[/{color}]"

    table.add_row(
        "Precision",
        f"{metrics_without['precision']:.3f}",
        f"{metrics_with['precision']:.3f}",
        fmt_delta(metrics_without['precision'], metrics_with['precision']),
    )
    table.add_row(
        "Recall",
        f"{metrics_without['recall']:.3f}",
        f"{metrics_with['recall']:.3f}",
        fmt_delta(metrics_without['recall'], metrics_with['recall']),
    )
    table.add_row(
        "F1 Score",
        f"{metrics_without['f1']:.3f}",
        f"{metrics_with['f1']:.3f}",
        fmt_delta(metrics_without['f1'], metrics_with['f1']),
    )
    table.add_row(
        "False Positives",
        str(metrics_without['false_positives']),
        str(metrics_with['false_positives']),
        fmt_delta(metrics_without['false_positives'], metrics_with['false_positives'], higher_is_better=False),
    )
    table.add_row(
        "Total Cost",
        f"${metrics_without['total_cost_usd']}",
        f"${metrics_with['total_cost_usd']}",
        fmt_delta(metrics_without['total_cost_usd'], metrics_with['total_cost_usd'], higher_is_better=False),
    )
    console.print(table)


if __name__ == "__main__":
    asyncio.run(main())

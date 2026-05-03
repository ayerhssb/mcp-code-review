"""Compare providers head-to-head on the eval dataset.

Runs the full eval suite once per provider, then prints a comparison table.
Lets you see which free model holds up and where paid Claude wins.

Usage:
    python evals/compare_providers.py --providers groq gemini anthropic
    python evals/compare_providers.py --providers groq ollama
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from src.config import settings
from src.models import ReviewRequest
from src.orchestrator import Orchestrator
from evals.run_eval import load_dataset, score_case, aggregate_metrics

console = Console()


async def run_with_provider(provider_name: str) -> dict:
    """Force all agents to use one provider, run the eval suite."""
    # Override every agent's provider to the same one for a clean comparison
    settings.llm_provider = provider_name
    settings.security_provider = provider_name
    settings.performance_provider = provider_name
    settings.style_provider = provider_name
    settings.critic_provider = provider_name
    # Clear per-agent model overrides so factory uses defaults
    settings.security_model = ""
    settings.performance_model = ""
    settings.style_model = ""
    settings.critic_model = ""

    cases = load_dataset(Path(__file__).parent / "dataset")
    console.print(f"\n[bold cyan]Running {len(cases)} cases on provider={provider_name}[/bold cyan]")

    # Need a fresh orchestrator so agents pick up the new provider config
    orch = Orchestrator()

    case_results = []
    total_cost = 0.0
    total_latency = 0.0

    for i, case in enumerate(cases, 1):
        try:
            start = time.time()
            review = await orch.review(ReviewRequest(diff=case["diff"]))
            elapsed = time.time() - start

            result = score_case(review.findings, case)
            result["latency_sec"] = round(elapsed, 2)
            result["cost_usd"] = review.stats.get("total_cost_usd", 0)
            case_results.append(result)
            total_cost += result["cost_usd"]
            total_latency += elapsed

            status = "✓" if result["passed"] else "✗"
            console.print(
                f"  [{i}/{len(cases)}] {case['id']} {status} "
                f"({elapsed:.1f}s, ${result['cost_usd']:.4f})"
            )
        except Exception as e:
            console.print(f"  [{i}/{len(cases)}] {case['id']} [red]FAILED: {e}[/red]")
            case_results.append({
                "case_id": case["id"], "passed": False, "true_positives": 0,
                "false_positives": 0, "false_negatives": len(case.get("expected_findings", [])),
                "is_negative": case.get("is_negative_test", False),
                "latency_sec": 0, "cost_usd": 0,
            })

    metrics = aggregate_metrics(case_results)
    metrics["total_cost_usd"] = round(total_cost, 4)
    metrics["avg_latency_sec"] = round(total_latency / len(cases), 2) if cases else 0
    metrics["provider"] = provider_name
    return metrics


async def main(provider_names: list[str]):
    results = []
    for provider in provider_names:
        try:
            r = await run_with_provider(provider)
            results.append(r)
        except Exception as e:
            console.print(f"[red]Failed to run {provider}: {e}[/red]")
            console.print(f"[dim]Tip: check that {provider.upper()}_API_KEY is set in .env[/dim]")

    if not results:
        console.print("[red]No providers ran successfully.[/red]")
        return

    # Comparison table
    console.print("\n[bold magenta]═══ Provider Comparison ═══[/bold magenta]")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Provider", style="cyan")
    table.add_column("F1", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Total Cost", justify="right")

    for r in results:
        cost_str = f"${r['total_cost_usd']:.4f}" if r['total_cost_usd'] > 0 else "[green]FREE[/green]"
        table.add_row(
            r["provider"],
            f"{r['f1']:.3f}",
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['pass_rate']*100:.0f}%",
            f"{r['avg_latency_sec']}s",
            cost_str,
        )
    console.print(table)

    # Save results
    out_path = Path(__file__).parent / "results" / "provider_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[dim]Saved to {out_path}[/dim]")

    # Recommendation
    console.print("\n[bold]Recommendations based on this run:[/bold]")
    best_f1 = max(results, key=lambda r: r["f1"])
    console.print(f"  • Best quality: [green]{best_f1['provider']}[/green] (F1={best_f1['f1']:.3f})")

    free_results = [r for r in results if r["total_cost_usd"] == 0]
    if free_results:
        best_free = max(free_results, key=lambda r: r["f1"])
        console.print(f"  • Best free option: [green]{best_free['provider']}[/green] (F1={best_free['f1']:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["groq", "gemini"],
        help="Providers to compare (any of: anthropic, groq, gemini, ollama)",
    )
    args = parser.parse_args()
    asyncio.run(main(args.providers))

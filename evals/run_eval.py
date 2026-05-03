"""Eval harness: run agents against the labeled dataset and compute metrics.

Usage:
    python evals/run_eval.py
    python evals/run_eval.py --no-critic   # compare with vs without critic
    python evals/run_eval.py --output evals/results/run_$(date +%s).json
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.config import settings
from src.models import ReviewRequest, Finding
from src.orchestrator import Orchestrator

console = Console()


def load_dataset(dataset_dir: Path) -> list[dict]:
    """Load all eval cases from JSON files."""
    cases = []
    for path in sorted(dataset_dir.glob("*.json")):
        with open(path) as f:
            cases.append(json.load(f))
    return cases


SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def matches_expected(finding: Finding, expected: dict) -> bool:
    """Check if a finding matches an expected finding spec.
    A match requires: same category + severity >= min_severity + at least one keyword hit.
    """
    if finding.category.value != expected["category"]:
        return False

    min_sev = SEVERITY_RANK.get(expected["min_severity"], 0)
    if SEVERITY_RANK.get(finding.severity.value, 0) < min_sev:
        return False

    text = (finding.title + " " + finding.description + " " + finding.suggestion).lower()
    keywords = [k.lower() for k in expected.get("keywords", [])]
    if not keywords:
        return True
    return any(k in text for k in keywords)


def score_case(findings: list[Finding], case: dict) -> dict:
    """Score one eval case. Returns per-case metrics."""
    expected = case.get("expected_findings", [])
    is_negative = case.get("is_negative_test", False)

    # For negative tests: score = (1 if no findings, else 0)
    if is_negative:
        max_fp = case.get("max_acceptable_false_positives", 0)
        false_positives = len(findings)
        return {
            "case_id": case["id"],
            "is_negative": True,
            "false_positives": false_positives,
            "passed": false_positives <= max_fp,
            "true_positives": 0,
            "false_negatives": 0,
            "expected_count": 0,
            "found_count": len(findings),
        }

    # For positive tests: count how many expected findings were matched
    matched_expected = set()
    matched_findings = set()
    for i, exp in enumerate(expected):
        for j, f in enumerate(findings):
            if j in matched_findings:
                continue
            if matches_expected(f, exp):
                matched_expected.add(i)
                matched_findings.add(j)
                break

    tp = len(matched_expected)
    fn = len(expected) - tp
    fp = len(findings) - len(matched_findings)

    return {
        "case_id": case["id"],
        "is_negative": False,
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "expected_count": len(expected),
        "found_count": len(findings),
        "passed": fn == 0,  # all expected findings found
    }


def aggregate_metrics(case_results: list[dict]) -> dict:
    """Compute precision, recall, F1 across all cases."""
    total_tp = sum(r["true_positives"] for r in case_results)
    total_fp = sum(r["false_positives"] for r in case_results)
    total_fn = sum(r["false_negatives"] for r in case_results)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    passed = sum(1 for r in case_results if r["passed"])

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "cases_passed": passed,
        "cases_total": len(case_results),
        "pass_rate": round(passed / len(case_results), 3) if case_results else 0.0,
    }


async def run_eval(no_critic: bool, output_path: str | None) -> dict:
    """Run the full eval suite."""
    # Check that the configured provider has its key set
    provider_keys = {
        "anthropic": settings.anthropic_api_key,
        "groq": settings.groq_api_key,
        "gemini": settings.gemini_api_key,
        "ollama": "no-key-needed",  # Ollama doesn't need a key
    }
    provider = settings.llm_provider.lower()
    if not provider_keys.get(provider):
        console.print(f"[red]ERROR: {provider.upper()}_API_KEY not set in .env[/red]")
        console.print(f"[dim]Current LLM_PROVIDER: {provider}[/dim]")
        sys.exit(1)

    if no_critic:
        settings.enable_critic = False
        console.print("[yellow]Running WITHOUT critic agent[/yellow]")

    dataset_dir = Path(__file__).parent / "dataset"
    cases = load_dataset(dataset_dir)
    console.print(f"\n[bold cyan]Running eval on {len(cases)} cases...[/bold cyan]\n")

    orch = Orchestrator()
    case_results = []
    total_cost = 0.0
    total_latency = 0.0
    raw_vs_final = []

    for i, case in enumerate(cases, 1):
        console.print(f"[{i}/{len(cases)}] {case['id']}", end=" ")
        start = time.time()
        review = await orch.review(ReviewRequest(diff=case["diff"]))
        elapsed = time.time() - start

        result = score_case(review.findings, case)
        result["latency_sec"] = round(elapsed, 2)
        result["cost_usd"] = review.stats.get("total_cost_usd", 0)
        result["raw_findings"] = review.stats.get("raw_findings", 0)
        result["final_findings"] = result["found_count"]
        case_results.append(result)
        raw_vs_final.append((review.stats.get("raw_findings", 0), result["found_count"]))

        total_cost += result["cost_usd"]
        total_latency += elapsed

        status = "[green]✓[/green]" if result["passed"] else "[red]✗[/red]"
        console.print(
            f"{status} TP={result['true_positives']} FP={result['false_positives']} "
            f"FN={result['false_negatives']} ({elapsed:.1f}s, ${result['cost_usd']:.4f})"
        )
        # Pause between cases to give Groq's TPM budget time to refresh
        await asyncio.sleep(5)

    # Aggregate
    metrics = aggregate_metrics(case_results)
    metrics["total_cost_usd"] = round(total_cost, 4)
    metrics["total_latency_sec"] = round(total_latency, 2)
    metrics["avg_latency_per_case"] = round(total_latency / len(cases), 2) if cases else 0
    metrics["critic_enabled"] = settings.enable_critic

    # Display summary
    console.print()
    table = Table(title="Aggregate Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white", justify="right")
    table.add_row("Precision", f"{metrics['precision']:.3f}")
    table.add_row("Recall", f"{metrics['recall']:.3f}")
    table.add_row("F1 Score", f"{metrics['f1']:.3f}")
    table.add_row("Cases Passed", f"{metrics['cases_passed']}/{metrics['cases_total']}")
    table.add_row("True Positives", str(metrics["true_positives"]))
    table.add_row("False Positives", str(metrics["false_positives"]))
    table.add_row("False Negatives", str(metrics["false_negatives"]))
    table.add_row("Total Cost", f"${metrics['total_cost_usd']}")
    table.add_row("Avg Latency", f"{metrics['avg_latency_per_case']}s")
    table.add_row("Critic Enabled", str(metrics["critic_enabled"]))
    console.print(table)

    # Critic impact
    if settings.enable_critic:
        total_raw = sum(r for r, _ in raw_vs_final)
        total_final = sum(f for _, f in raw_vs_final)
        if total_raw > 0:
            reduction = (1 - total_final / total_raw) * 100
            console.print(Panel(
                f"Raw findings (before critic): {total_raw}\n"
                f"Final findings (after critic): {total_final}\n"
                f"Critic reduced findings by [bold green]{reduction:.1f}%[/bold green]",
                title="Critic Impact",
                border_style="green",
            ))

    # Save results
    if output_path:
        output = {
            "metrics": metrics,
            "case_results": case_results,
            "model": settings.claude_model,
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        console.print(f"\n[dim]Results saved to {output_path}[/dim]")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-critic", action="store_true", help="Disable critic agent")
    parser.add_argument("--output", default="evals/results/latest.json", help="Output JSON path")
    args = parser.parse_args()

    asyncio.run(run_eval(args.no_critic, args.output))


if __name__ == "__main__":
    main()

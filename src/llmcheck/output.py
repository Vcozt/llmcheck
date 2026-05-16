"""Output formatters: rich table, JSON, markdown."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from llmcheck.benchmark import BenchmarkResult
from llmcheck.checker import CheckResult


def format_check_table(results: list[CheckResult], console: Console) -> None:
    table = Table(title="LLM Endpoint Check", show_lines=False)
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Model", style="magenta")
    table.add_column("Status", justify="center")
    table.add_column("TTFB", justify="right", style="yellow")
    table.add_column("Total", justify="right", style="yellow")
    table.add_column("Tokens", justify="right")
    table.add_column("t/s", justify="right", style="green")
    table.add_column("Note", overflow="fold", max_width=40)

    for r in results:
        if r.ok:
            status = Text("✓ OK", style="bold green")
        else:
            status = Text(f"✗ {r.status_code or 'ERR'}", style="bold red")

        ttfb = f"{r.ttfb_ms:.0f}ms" if r.ttfb_ms is not None else "-"
        total = f"{r.total_ms:.0f}ms" if r.total_ms is not None else "-"
        toks = (
            f"{r.completion_tokens or 0}/{r.total_tokens or 0}"
            if r.total_tokens
            else (str(r.completion_tokens) if r.completion_tokens else "-")
        )
        tps = f"{r.tokens_per_second:.1f}" if r.tokens_per_second else "-"
        note = ""
        if not r.ok:
            note = (r.error or "")[:60]
        elif r.response_text:
            note = r.response_text.strip()[:40]

        table.add_row(r.provider, r.model, status, ttfb, total, toks, tps, note)

    console.print(table)


def format_benchmark_table(results: list[BenchmarkResult], console: Console) -> None:
    table = Table(title="LLM Endpoint Benchmark", show_lines=False)
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Model", style="magenta")
    table.add_column("Success", justify="center")
    table.add_column("TTFB avg", justify="right", style="yellow")
    table.add_column("Total p50", justify="right", style="yellow")
    table.add_column("Total p95", justify="right", style="yellow")
    table.add_column("t/s avg", justify="right", style="green")
    table.add_column("Note", overflow="fold", max_width=40)

    for r in results:
        rate = r.success_rate * 100
        if rate >= 100:
            status_style = "bold green"
        elif rate >= 50:
            status_style = "bold yellow"
        else:
            status_style = "bold red"
        success = Text(f"{r.successes}/{r.iterations}", style=status_style)

        def _fmt(x: float | None) -> str:
            return f"{x:.0f}ms" if x is not None else "-"

        tps = f"{r.tps_avg:.1f}" if r.tps_avg else "-"
        note = r.errors[0][:60] if r.errors else ""
        table.add_row(
            r.provider,
            r.model,
            success,
            _fmt(r.ttfb_ms_avg),
            _fmt(r.total_ms_p50),
            _fmt(r.total_ms_p95),
            tps,
            note,
        )
    console.print(table)


def to_json(results: list[Any]) -> str:
    """Serialize CheckResult or BenchmarkResult lists to JSON."""

    def _clean(d: dict[str, Any]) -> dict[str, Any]:
        # Remove non-serializable raw fields and nested raw_results details
        out = {}
        for k, v in d.items():
            if k == "raw":
                continue
            if k == "raw_results":
                out[k] = [_clean(asdict(rr)) for rr in v]
                continue
            out[k] = v
        return out

    payload = [_clean(asdict(r)) for r in results]
    return json.dumps(payload, indent=2, default=str)


def to_markdown(results: list[Any]) -> str:
    """Render results as a markdown table."""
    if not results:
        return "_No results._\n"

    first = results[0]
    if isinstance(first, CheckResult):
        lines = [
            "| Provider | Model | OK | TTFB (ms) | Total (ms) | Tokens | t/s | Note |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in results:
            text = (r.error if not r.ok else (r.response_text or ""))
            note = text.strip().replace("|", "\\|")[:60]
            ttfb = f"{r.ttfb_ms:.0f}" if r.ttfb_ms is not None else "-"
            total = f"{r.total_ms:.0f}" if r.total_ms is not None else "-"
            tps = f"{r.tokens_per_second:.1f}" if r.tokens_per_second else "-"
            lines.append(
                f"| {r.provider} | `{r.model}` | "
                f"{'✓' if r.ok else '✗'} | "
                f"{ttfb} | {total} | "
                f"{r.completion_tokens or '-'} | "
                f"{tps} | {note} |"
            )
        return "\n".join(lines) + "\n"

    if isinstance(first, BenchmarkResult):
        header = (
            "| Provider | Model | Success | TTFB avg (ms) | Total p50 (ms) | "
            "Total p95 (ms) | t/s avg | Note |"
        )
        lines = [
            header,
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in results:
            note = (r.errors[0] if r.errors else "").replace("|", "\\|")[:60]
            ttfb = f"{r.ttfb_ms_avg:.0f}" if r.ttfb_ms_avg else "-"
            p50 = f"{r.total_ms_p50:.0f}" if r.total_ms_p50 else "-"
            p95 = f"{r.total_ms_p95:.0f}" if r.total_ms_p95 else "-"
            tps = f"{r.tps_avg:.1f}" if r.tps_avg else "-"
            lines.append(
                f"| {r.provider} | `{r.model}` | "
                f"{r.successes}/{r.iterations} | "
                f"{ttfb} | {p50} | {p95} | {tps} | {note} |"
            )
        return "\n".join(lines) + "\n"

    return f"_Unsupported result type: {type(first).__name__}_\n"

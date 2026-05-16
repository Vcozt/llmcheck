"""Benchmark: run multiple iterations and compute stats."""
from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass, field
from typing import Any

from llmcheck.checker import CheckResult, check_endpoint


@dataclass
class BenchmarkResult:
    """Aggregated stats across N iterations."""

    provider: str
    base_url: str
    model: str
    iterations: int
    successes: int
    failures: int
    # Latency stats (ms)
    ttfb_ms_p50: float | None = None
    ttfb_ms_p95: float | None = None
    ttfb_ms_avg: float | None = None
    total_ms_p50: float | None = None
    total_ms_p95: float | None = None
    total_ms_avg: float | None = None
    # Throughput
    tps_avg: float | None = None
    tps_max: float | None = None
    # Detail
    errors: list[str] = field(default_factory=list)
    raw_results: list[CheckResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if self.iterations == 0:
            return 0.0
        return self.successes / self.iterations

    def summary(self) -> str:
        rate = f"{self.success_rate * 100:.0f}%"
        if self.successes == 0:
            err = self.errors[0][:80] if self.errors else "all failed"
            return f"FAIL {rate} ({err})"
        parts = [f"ok={rate}"]
        if self.ttfb_ms_avg is not None:
            parts.append(f"ttfb={self.ttfb_ms_avg:.0f}ms")
        if self.total_ms_p95 is not None:
            parts.append(f"p95={self.total_ms_p95:.0f}ms")
        if self.tps_avg:
            parts.append(f"{self.tps_avg:.1f}t/s")
        return " ".join(parts)


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


async def benchmark_endpoint(
    base_url: str,
    api_key: str,
    model: str,
    *,
    provider: str = "custom",
    iterations: int = 5,
    concurrency: int = 1,
    prompt: str = "Reply with just: OK",
    max_tokens: int = 16,
    stream: bool = False,
    timeout: float = 30.0,
    extra_headers: dict[str, str] | None = None,
) -> BenchmarkResult:
    """Run N iterations against an endpoint and return aggregated stats."""
    sem = asyncio.Semaphore(concurrency)

    async def one() -> CheckResult:
        async with sem:
            return await check_endpoint(
                base_url=base_url,
                api_key=api_key,
                model=model,
                provider=provider,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=stream,
                timeout=timeout,
                extra_headers=extra_headers,
            )

    results = await asyncio.gather(*[one() for _ in range(iterations)])
    return _aggregate(results, provider, base_url, model)


def _aggregate(
    results: list[CheckResult], provider: str, base_url: str, model: str
) -> BenchmarkResult:
    successes = [r for r in results if r.ok]
    failures = [r for r in results if not r.ok]

    bench = BenchmarkResult(
        provider=provider,
        base_url=base_url,
        model=model,
        iterations=len(results),
        successes=len(successes),
        failures=len(failures),
        errors=[r.error or "unknown" for r in failures],
        raw_results=results,
    )

    if not successes:
        return bench

    ttfbs = [r.ttfb_ms for r in successes if r.ttfb_ms is not None]
    totals = [r.total_ms for r in successes if r.total_ms is not None]
    tps_vals = [r.tokens_per_second for r in successes if r.tokens_per_second]

    if ttfbs:
        bench.ttfb_ms_p50 = _percentile(ttfbs, 50)
        bench.ttfb_ms_p95 = _percentile(ttfbs, 95)
        bench.ttfb_ms_avg = statistics.mean(ttfbs)
    if totals:
        bench.total_ms_p50 = _percentile(totals, 50)
        bench.total_ms_p95 = _percentile(totals, 95)
        bench.total_ms_avg = statistics.mean(totals)
    if tps_vals:
        bench.tps_avg = statistics.mean(tps_vals)
        bench.tps_max = max(tps_vals)

    return bench


def benchmark_endpoint_sync(*args: Any, **kwargs: Any) -> BenchmarkResult:
    return asyncio.run(benchmark_endpoint(*args, **kwargs))

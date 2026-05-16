"""llmcheck - Universal health checker for OpenAI-compatible LLM endpoints."""

__version__ = "0.1.0"

from llmcheck.benchmark import BenchmarkResult, benchmark_endpoint
from llmcheck.checker import CheckResult, check_endpoint

__all__ = ["CheckResult", "check_endpoint", "BenchmarkResult", "benchmark_endpoint"]

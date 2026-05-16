"""Smoke + unit tests for llmcheck core."""
from __future__ import annotations

import json

import httpx
import pytest

from llmcheck.benchmark import _aggregate, _percentile
from llmcheck.checker import CheckResult, _normalize_base_url, _unwrap_error, check_endpoint
from llmcheck.output import to_json, to_markdown
from llmcheck.profiles import (
    BUILTIN_PROFILES,
    get_profile,
    load_profiles,
)


# ---------------- helpers ----------------
def test_normalize_base_url_appends_v1():
    assert _normalize_base_url("https://example.com") == "https://example.com/v1"
    assert _normalize_base_url("https://example.com/") == "https://example.com/v1"
    assert _normalize_base_url("https://example.com/v1") == "https://example.com/v1"
    assert _normalize_base_url("https://example.com/v1/") == "https://example.com/v1"


def test_unwrap_error_with_chain():
    inner = RuntimeError("inner")
    outer = httpx.HTTPError("outer")
    outer.__cause__ = inner
    assert _unwrap_error(outer) == "RuntimeError: inner"


def test_unwrap_error_special_cases_invalid_endpoint():
    inner = ValueError("port out of range")
    outer = RuntimeError("wrap")
    outer.__cause__ = inner
    assert _unwrap_error(outer) == "invalid endpoint: port out of range"


def test_unwrap_error_no_cause():
    assert _unwrap_error(ValueError("x")) is None


# ---------------- percentile ----------------
def test_percentile_single():
    assert _percentile([100.0], 50) == 100.0


def test_percentile_basic():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(vals, 50) == 3.0
    assert _percentile(vals, 100) == 5.0
    assert _percentile(vals, 0) == 1.0


def test_percentile_empty():
    assert _percentile([], 50) is None


# ---------------- benchmark aggregate ----------------
def test_aggregate_all_success():
    results = [
        CheckResult("p", "u", "m", ok=True, ttfb_ms=100, total_ms=200, completion_tokens=10,
                    tokens_per_second=50.0),
        CheckResult("p", "u", "m", ok=True, ttfb_ms=200, total_ms=300, completion_tokens=10,
                    tokens_per_second=33.3),
    ]
    bench = _aggregate(results, "p", "u", "m")
    assert bench.successes == 2
    assert bench.failures == 0
    assert bench.success_rate == 1.0
    assert bench.ttfb_ms_avg == 150.0
    assert bench.tps_avg is not None and bench.tps_avg > 0


def test_aggregate_all_fail():
    results = [
        CheckResult("p", "u", "m", ok=False, error="boom"),
        CheckResult("p", "u", "m", ok=False, error="boom"),
    ]
    bench = _aggregate(results, "p", "u", "m")
    assert bench.successes == 0
    assert bench.failures == 2
    assert bench.success_rate == 0.0
    assert bench.ttfb_ms_avg is None


# ---------------- profiles ----------------
def test_builtin_profiles_have_required_fields():
    for name, p in BUILTIN_PROFILES.items():
        assert p.name == name
        assert p.base_url.startswith("http")
        # Local profiles have inline keys, others have env var name
        assert p.api_key or p.api_key_env, f"profile {name} has neither key nor env"


def test_get_profile_returns_none_for_unknown():
    assert get_profile("__not_a_real_profile__") is None


def test_load_profiles_includes_builtins():
    profiles = load_profiles()
    assert "openai" in profiles
    assert "9router" in profiles
    assert profiles["openai"].api_key_env == "OPENAI_API_KEY"


# ---------------- output ----------------
def test_to_json_strips_raw_field():
    r = CheckResult("p", "u", "m", ok=True, raw={"big": "data"})
    payload = json.loads(to_json([r]))
    assert "raw" not in payload[0]
    assert payload[0]["provider"] == "p"


def test_to_markdown_check_result():
    r = CheckResult(
        "p", "u", "m", ok=True, ttfb_ms=100, total_ms=200, completion_tokens=5,
        tokens_per_second=25.0, response_text="hi"
    )
    md = to_markdown([r])
    assert "| p |" in md
    assert "| `m` |" in md
    assert "100" in md
    assert "200" in md


def test_to_markdown_handles_empty():
    assert "No results" in to_markdown([])


# ---------------- live-ish: mock server with httpx mock ----------------
@pytest.mark.asyncio
async def test_check_endpoint_success(monkeypatch):
    """Simulate a successful chat-completions response."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "x",
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    transport = httpx.MockTransport(handler)
    # Patch AsyncClient default to use MockTransport
    real_client = httpx.AsyncClient

    class _Client(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("llmcheck.checker.httpx.AsyncClient", _Client)

    result = await check_endpoint(
        base_url="https://fake/v1",
        api_key="key",
        model="m",
        provider="p",
    )
    assert result.ok
    assert result.status_code == 200
    assert result.completion_tokens == 1
    assert result.response_text == "OK"


@pytest.mark.asyncio
async def test_check_endpoint_http_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text='{"error":"bad key"}')

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    class _Client(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("llmcheck.checker.httpx.AsyncClient", _Client)

    result = await check_endpoint(
        base_url="https://fake/v1",
        api_key="key",
        model="m",
        provider="p",
    )
    assert not result.ok
    assert result.status_code == 401
    assert "bad key" in (result.error or "")


@pytest.mark.asyncio
async def test_check_endpoint_invalid_url():
    """Invalid port should be caught, not blow up the process."""
    result = await check_endpoint(
        base_url="http://localhost:99999",
        api_key="key",
        model="m",
        provider="p",
        timeout=2.0,
    )
    assert not result.ok
    assert result.error is not None
    # Should not contain the raw OverflowError leak
    assert "OverflowError" not in (result.error or "") or "invalid endpoint" in (result.error or "")


# Allow running this file directly without pytest
if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

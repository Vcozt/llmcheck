"""Core endpoint check: latency, error rate, streaming support, TPS."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class CheckResult:
    """Result of a single endpoint check."""

    provider: str
    base_url: str
    model: str
    ok: bool
    status_code: int | None = None
    error: str | None = None
    # Timing
    connect_ms: float | None = None
    ttfb_ms: float | None = None  # time to first byte / first token
    total_ms: float | None = None
    # Tokens
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    # Throughput
    tokens_per_second: float | None = None
    # Capabilities
    supports_stream: bool | None = None
    response_text: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if not self.ok:
            return f"FAIL [{self.status_code}] {self.error}"
        parts = []
        if self.ttfb_ms is not None:
            parts.append(f"ttfb={self.ttfb_ms:.0f}ms")
        if self.total_ms is not None:
            parts.append(f"total={self.total_ms:.0f}ms")
        if self.tokens_per_second:
            parts.append(f"{self.tokens_per_second:.1f}t/s")
        if self.completion_tokens:
            parts.append(f"out={self.completion_tokens}t")
        return "OK " + " ".join(parts) if parts else "OK"


def _normalize_base_url(base_url: str) -> str:
    """Strip trailing /, ensure /v1 if missing."""
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1") and "/v1/" not in base_url and "/openai" not in base_url:
        # Most OpenAI-compatible endpoints expect /v1
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"
    return base_url


def _unwrap_error(exc: BaseException) -> str | None:
    """Return a friendly first-cause string from an ExceptionGroup or chained exception."""
    # py3.11+ ExceptionGroup
    inner = getattr(exc, "exceptions", None)
    if inner:
        first = next(iter(inner), None)
        if first is not None:
            if isinstance(first, (ValueError, OverflowError)):
                return f"invalid endpoint: {first}"
            return f"{type(first).__name__}: {first}"
    # Chained __cause__ / __context__
    cause = exc.__cause__ or exc.__context__
    if cause is not None and cause is not exc:
        if isinstance(cause, (ValueError, OverflowError)):
            return f"invalid endpoint: {cause}"
        return f"{type(cause).__name__}: {cause}"
    return None


async def check_endpoint(
    base_url: str,
    api_key: str,
    model: str,
    *,
    provider: str = "custom",
    prompt: str = "Reply with just: OK",
    max_tokens: int = 16,
    stream: bool = False,
    timeout: float = 30.0,
    extra_headers: dict[str, str] | None = None,
) -> CheckResult:
    """Run a single chat-completions check against an OpenAI-compatible endpoint."""
    base_url = _normalize_base_url(base_url)
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }

    result = CheckResult(
        provider=provider,
        base_url=base_url,
        model=model,
        ok=False,
        supports_stream=stream,
    )

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if stream:
                return await _check_stream(client, url, headers, payload, result, start)
            return await _check_oneshot(client, url, headers, payload, result, start)
    except httpx.TimeoutException:
        result.error = f"timeout after {timeout}s"
    except httpx.ConnectError as e:
        result.error = f"connection error: {e}"
    except httpx.HTTPError as e:
        result.error = f"{type(e).__name__}: {e}"
    except (ValueError, OverflowError) as e:
        # Bad URL / invalid port etc.
        result.error = f"invalid endpoint: {e}"
    except Exception as e:
        # On Python 3.11+ httpx may surface ExceptionGroup; unwrap to the cause.
        msg = _unwrap_error(e)
        result.error = msg or f"{type(e).__name__}: {e}"
    return result


async def _check_oneshot(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    result: CheckResult,
    start: float,
) -> CheckResult:
    response = await client.post(url, headers=headers, json=payload)
    result.status_code = response.status_code
    result.total_ms = (time.perf_counter() - start) * 1000
    result.ttfb_ms = result.total_ms  # for non-streaming, ttfb == total

    if response.status_code != 200:
        result.error = response.text[:300]
        return result

    try:
        data = response.json()
        result.raw = data
        choice = (data.get("choices") or [{}])[0]
        result.response_text = (choice.get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        result.prompt_tokens = usage.get("prompt_tokens")
        result.completion_tokens = usage.get("completion_tokens")
        result.total_tokens = usage.get("total_tokens")
        if result.completion_tokens and result.total_ms:
            result.tokens_per_second = result.completion_tokens / (result.total_ms / 1000)
        result.ok = True
    except Exception as e:
        result.error = f"parse error: {e}"
    return result


async def _check_stream(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    result: CheckResult,
    start: float,
) -> CheckResult:
    chunks: list[str] = []
    first_token_at: float | None = None
    completion_tokens = 0
    last_usage: dict[str, Any] = {}

    async with client.stream("POST", url, headers=headers, json=payload) as response:
        result.status_code = response.status_code
        if response.status_code != 200:
            body = await response.aread()
            result.error = body.decode(errors="replace")[:300]
            return result

        async for line in response.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks.append(content)
                    completion_tokens += 1
            if "usage" in evt and evt["usage"]:
                last_usage = evt["usage"]

    end = time.perf_counter()
    result.total_ms = (end - start) * 1000
    if first_token_at:
        result.ttfb_ms = (first_token_at - start) * 1000
    result.response_text = "".join(chunks)
    if last_usage:
        result.prompt_tokens = last_usage.get("prompt_tokens")
        result.completion_tokens = last_usage.get("completion_tokens", completion_tokens)
        result.total_tokens = last_usage.get("total_tokens")
    else:
        result.completion_tokens = completion_tokens

    if result.completion_tokens and first_token_at:
        gen_time = end - first_token_at
        if gen_time > 0:
            result.tokens_per_second = result.completion_tokens / gen_time
    result.ok = bool(chunks)
    if not result.ok and not result.error:
        result.error = "stream returned no content"
    return result


def check_endpoint_sync(*args: Any, **kwargs: Any) -> CheckResult:
    """Sync wrapper around check_endpoint."""
    return asyncio.run(check_endpoint(*args, **kwargs))

"""CLI entrypoint."""
from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterable
from pathlib import Path

import click
from rich.console import Console

from llmcheck import __version__
from llmcheck.benchmark import benchmark_endpoint
from llmcheck.checker import check_endpoint
from llmcheck.output import (
    format_benchmark_table,
    format_check_table,
    to_json,
    to_markdown,
)
from llmcheck.profiles import (
    BUILTIN_PROFILES,
    Profile,
    get_profile,
    load_profiles,
    save_profile,
)

console = Console()


def _resolve_endpoint(
    profile_name: str | None,
    base_url: str | None,
    api_key: str | None,
    api_key_env: str | None,
    model: str | None,
) -> tuple[str, str, str, str, dict[str, str]]:
    """Returns (provider_name, base_url, api_key, model, extra_headers)."""
    extra_headers: dict[str, str] = {}
    if profile_name:
        profile = get_profile(profile_name)
        if not profile:
            click.echo(f"Profile '{profile_name}' not found. Run: llmcheck profiles list", err=True)
            sys.exit(2)
        base_url = base_url or profile.base_url
        if not api_key:
            api_key = profile.resolve_api_key()
        if not model:
            model = profile.default_model
        extra_headers = dict(profile.extra_headers or {})
        provider = profile_name
    else:
        provider = "custom"

    if not base_url:
        click.echo("Missing --base-url (or use --profile).", err=True)
        sys.exit(2)
    if not api_key:
        if api_key_env:
            import os

            api_key = os.environ.get(api_key_env)
        if not api_key:
            click.echo(
                "Missing API key. Pass --api-key, --api-key-env, or use a profile.", err=True
            )
            sys.exit(2)
    if not model:
        click.echo("Missing --model (and profile has no default_model).", err=True)
        sys.exit(2)
    return provider, base_url, api_key, model, extra_headers


def _emit(results: Iterable, fmt: str, output_path: Path | None) -> None:
    results_list = list(results)
    if fmt == "json":
        text = to_json(results_list)
    elif fmt == "markdown":
        text = to_markdown(results_list)
    else:
        return  # rich already printed by caller
    if output_path:
        output_path.write_text(text)
        console.print(f"[dim]Wrote {len(text)} bytes to {output_path}[/dim]")
    else:
        click.echo(text)


@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="llmcheck")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Universal health checker for OpenAI-compatible LLM endpoints."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


# ---------------- check ----------------
@main.command()
@click.option("--profile", "profile_name", help="Use a saved or built-in profile.")
@click.option("--base-url", help="OpenAI-compatible base URL (e.g. https://api.openai.com/v1).")
@click.option("--api-key", help="API key (use --api-key-env or profile to avoid leaking).")
@click.option("--api-key-env", help="Environment variable that holds the API key.")
@click.option("--model", "-m", help="Model id to test.")
@click.option("--prompt", default="Reply with just: OK", show_default=True)
@click.option("--max-tokens", default=16, show_default=True, type=int)
@click.option("--stream/--no-stream", default=False, help="Use streaming chat-completions.")
@click.option("--timeout", default=30.0, show_default=True, type=float)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json", "markdown"]),
    default="table",
    show_default=True,
)
@click.option("--output", "-o", type=click.Path(path_type=Path), help="Write report to file.")
def check(
    profile_name: str | None,
    base_url: str | None,
    api_key: str | None,
    api_key_env: str | None,
    model: str | None,
    prompt: str,
    max_tokens: int,
    stream: bool,
    timeout: float,
    fmt: str,
    output: Path | None,
) -> None:
    """Run a single health check against one endpoint."""
    provider, base_url, api_key, model, extra_headers = _resolve_endpoint(
        profile_name, base_url, api_key, api_key_env, model
    )

    with console.status(f"Checking {provider}/{model}..."):
        result = asyncio.run(
            check_endpoint(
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
        )

    if fmt == "table":
        format_check_table([result], console)
    else:
        _emit([result], fmt, output)
    sys.exit(0 if result.ok else 1)


# ---------------- benchmark ----------------
@main.command()
@click.option("--profile", "profile_name")
@click.option("--base-url")
@click.option("--api-key")
@click.option("--api-key-env")
@click.option("--model", "-m")
@click.option("--iterations", "-n", default=5, show_default=True, type=int)
@click.option("--concurrency", "-c", default=1, show_default=True, type=int)
@click.option("--prompt", default="Reply with just: OK", show_default=True)
@click.option("--max-tokens", default=16, show_default=True, type=int)
@click.option("--stream/--no-stream", default=False)
@click.option("--timeout", default=30.0, show_default=True, type=float)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json", "markdown"]),
    default="table",
    show_default=True,
)
@click.option("--output", "-o", type=click.Path(path_type=Path))
def benchmark(
    profile_name: str | None,
    base_url: str | None,
    api_key: str | None,
    api_key_env: str | None,
    model: str | None,
    iterations: int,
    concurrency: int,
    prompt: str,
    max_tokens: int,
    stream: bool,
    timeout: float,
    fmt: str,
    output: Path | None,
) -> None:
    """Benchmark an endpoint over N iterations (with optional concurrency)."""
    provider, base_url, api_key, model, extra_headers = _resolve_endpoint(
        profile_name, base_url, api_key, api_key_env, model
    )

    msg = f"Benchmarking {provider}/{model} ({iterations} iters, c={concurrency})..."
    with console.status(msg):
        result = asyncio.run(
            benchmark_endpoint(
                base_url=base_url,
                api_key=api_key,
                model=model,
                provider=provider,
                iterations=iterations,
                concurrency=concurrency,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=stream,
                timeout=timeout,
                extra_headers=extra_headers,
            )
        )

    if fmt == "table":
        format_benchmark_table([result], console)
    else:
        _emit([result], fmt, output)
    sys.exit(0 if result.successes > 0 else 1)


# ---------------- compare ----------------
@main.command()
@click.argument("targets", nargs=-1, required=True)
@click.option(
    "--prompt",
    default="Write a haiku about networking.",
    show_default=True,
    help="Shared prompt sent to every target.",
)
@click.option("--max-tokens", default=64, show_default=True, type=int)
@click.option("--stream/--no-stream", default=True, help="Default streaming for fairer TTFB.")
@click.option("--iterations", "-n", default=1, show_default=True, type=int)
@click.option("--concurrency", "-c", default=1, show_default=True, type=int)
@click.option("--timeout", default=30.0, show_default=True, type=float)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json", "markdown"]),
    default="table",
    show_default=True,
)
@click.option("--output", "-o", type=click.Path(path_type=Path))
def compare(
    targets: tuple[str, ...],
    prompt: str,
    max_tokens: int,
    stream: bool,
    iterations: int,
    concurrency: int,
    timeout: float,
    fmt: str,
    output: Path | None,
) -> None:
    """Compare multiple endpoints side-by-side.

    TARGETS are profile/model pairs:

      llmcheck compare openai/gpt-4o-mini openrouter/llama-3.3-70b 9router/Kiro

    Or arbitrary URL=model entries via --base-url not supported here; use profiles.
    """
    parsed: list[tuple[str, str]] = []
    for t in targets:
        if "/" not in t:
            click.echo(
                f"Target '{t}' must be 'profile/model' (e.g. openai/gpt-4o-mini).", err=True
            )
            sys.exit(2)
        prof, _, mdl = t.partition("/")
        parsed.append((prof, mdl))

    async def run_all():
        tasks = []
        for prof_name, mdl in parsed:
            profile = get_profile(prof_name)
            if not profile:
                click.echo(f"Skipping unknown profile '{prof_name}'.", err=True)
                continue
            api_key = profile.resolve_api_key()
            if not api_key:
                click.echo(
                    f"Skipping '{prof_name}': API key not set "
                    f"(env {profile.api_key_env or 'inline'}).",
                    err=True,
                )
                continue
            if iterations > 1:
                tasks.append(
                    benchmark_endpoint(
                        base_url=profile.base_url,
                        api_key=api_key,
                        model=mdl,
                        provider=prof_name,
                        iterations=iterations,
                        concurrency=concurrency,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        stream=stream,
                        timeout=timeout,
                        extra_headers=profile.extra_headers,
                    )
                )
            else:
                tasks.append(
                    check_endpoint(
                        base_url=profile.base_url,
                        api_key=api_key,
                        model=mdl,
                        provider=prof_name,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        stream=stream,
                        timeout=timeout,
                        extra_headers=profile.extra_headers,
                    )
                )
        return await asyncio.gather(*tasks)

    with console.status(f"Comparing {len(parsed)} endpoints..."):
        results = asyncio.run(run_all())

    if not results:
        click.echo("No targets ran.", err=True)
        sys.exit(2)

    if fmt == "table":
        if iterations > 1:
            format_benchmark_table(results, console)
        else:
            format_check_table(results, console)
    else:
        _emit(results, fmt, output)


# ---------------- profiles ----------------
@main.group()
def profiles() -> None:
    """Manage saved endpoint profiles."""


@profiles.command("list")
def profiles_list() -> None:
    """List all profiles (built-in + user)."""
    all_profiles = load_profiles()
    from rich.table import Table

    table = Table(title="llmcheck profiles")
    table.add_column("Name", style="cyan")
    table.add_column("Base URL")
    table.add_column("Default Model", style="magenta")
    table.add_column("API key", style="dim")
    table.add_column("Type")

    for name, p in sorted(all_profiles.items()):
        is_builtin = name in BUILTIN_PROFILES
        if p.api_key:
            key = "(inline)"
        elif p.api_key_env:
            import os

            key = f"${p.api_key_env}" + (" ✓" if os.environ.get(p.api_key_env) else " ✗")
        else:
            key = "(none)"
        table.add_row(
            name,
            p.base_url,
            p.default_model or "-",
            key,
            "built-in" if is_builtin else "user",
        )
    console.print(table)


@profiles.command("add")
@click.argument("name")
@click.option("--base-url", required=True)
@click.option("--default-model", required=True)
@click.option("--api-key-env", help="Env var that holds the key (recommended).")
@click.option("--api-key", help="Inline key (NOT recommended; saved to disk).")
def profiles_add(
    name: str,
    base_url: str,
    default_model: str,
    api_key_env: str | None,
    api_key: str | None,
) -> None:
    """Save a new profile."""
    profile = Profile(
        name=name,
        base_url=base_url,
        default_model=default_model,
        api_key_env=api_key_env,
        api_key=api_key,
    )
    path = save_profile(profile)
    click.echo(f"Saved profile '{name}' to {path}")


if __name__ == "__main__":
    main()

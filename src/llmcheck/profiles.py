"""Profile/preset management.

Profiles let users save base_url + api_key + default model under a name,
so they don't have to retype them every check. Stored in YAML-free JSON
at ~/.config/llmcheck/profiles.json (or $LLMCHECK_PROFILES).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Profile:
    name: str
    base_url: str
    api_key_env: str | None = None  # name of env var holding the key
    api_key: str | None = None  # OR inline (not recommended)
    default_model: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


# Built-in presets so users get going fast.
BUILTIN_PROFILES: dict[str, Profile] = {
    "openai": Profile(
        name="openai",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
    ),
    "anthropic": Profile(
        name="anthropic",
        base_url="https://api.anthropic.com/v1",
        api_key_env="ANTHROPIC_API_KEY",
        default_model="claude-3-5-haiku-latest",
    ),
    "openrouter": Profile(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="meta-llama/llama-3.3-70b-instruct",
    ),
    "groq": Profile(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
    ),
    "nvidia": Profile(
        name="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        default_model="meta/llama-3.3-70b-instruct",
    ),
    "deepseek": Profile(
        name="deepseek",
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
    ),
    "mimo": Profile(
        name="mimo",
        base_url="https://api.mimo.xiaomi.com/v1",
        api_key_env="MIMO_API_KEY",
        default_model="mimo-v2.5",
    ),
    "9router": Profile(
        name="9router",
        base_url="http://localhost:20128/v1",
        api_key_env="ROUTER_API_KEY",
        default_model="Kiro",
    ),
    "ollama": Profile(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        default_model="llama3.2",
    ),
    "lmstudio": Profile(
        name="lmstudio",
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        default_model="local-model",
    ),
}


def _config_path() -> Path:
    override = os.environ.get("LLMCHECK_PROFILES")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "llmcheck" / "profiles.json"


def load_profiles() -> dict[str, Profile]:
    """Built-in + user-saved profiles (user wins on name collision)."""
    profiles = dict(BUILTIN_PROFILES)
    path = _config_path()
    if path.exists():
        try:
            data: dict[str, Any] = json.loads(path.read_text())
            for name, raw in (data.get("profiles") or {}).items():
                profiles[name] = Profile(
                    name=name,
                    base_url=raw["base_url"],
                    api_key_env=raw.get("api_key_env"),
                    api_key=raw.get("api_key"),
                    default_model=raw.get("default_model"),
                    extra_headers=raw.get("extra_headers") or {},
                )
        except Exception:
            # Don't crash on bad config; fall back to built-ins
            pass
    return profiles


def get_profile(name: str) -> Profile | None:
    return load_profiles().get(name)


def save_profile(profile: Profile) -> Path:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"profiles": {}}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {"profiles": {}}
    data.setdefault("profiles", {})[profile.name] = {
        "base_url": profile.base_url,
        "api_key_env": profile.api_key_env,
        "api_key": profile.api_key,
        "default_model": profile.default_model,
        "extra_headers": profile.extra_headers or {},
    }
    path.write_text(json.dumps(data, indent=2))
    return path

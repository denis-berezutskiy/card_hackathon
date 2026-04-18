"""Unified LLM provider. Three backends:

- `claude-cli`: shells out to the local `claude` CLI (Claude Code). Uses its
  OAuth session — no API key needed. This is what the evolutionary loop used
  during the winning tournament run (Claude Opus 4.7 as the meta-LLM).
- `claude`: Anthropic API direct. Requires ANTHROPIC_API_KEY and credit.
- `deepseek`: OpenAI-compatible HTTP API. Requires DEEPSEEK_API_KEY. Cheap,
  useful for bulk offline testing.

Selected via env var LLM_PROVIDER=claude-cli|claude|deepseek (default: claude-cli).

Keys are read from environment variables. If a `.env` file exists at the
repo root it is loaded first via python-dotenv so local development does
not require exporting variables manually.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

import httpx

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Key loading                                                                  #
# --------------------------------------------------------------------------- #

# Best-effort load of a repo-root .env. Safe no-op if dotenv isn't installed
# or no file exists. Explicit env vars always win over .env contents.
try:
    from dotenv import load_dotenv
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    load_dotenv(_REPO_ROOT / ".env", override=False)
except ImportError:
    pass


def _load_deepseek_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    raise RuntimeError(
        "DeepSeek API key not found. Set DEEPSEEK_API_KEY in your environment "
        "or create a .env file at the repo root (see .env.example)."
    )


def _load_anthropic_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    raise RuntimeError(
        "Anthropic API key not found. Set ANTHROPIC_API_KEY in your environment "
        "or create a .env file at the repo root (see .env.example). "
        "Alternatively, use provider='claude-cli' which uses the local `claude` "
        "CLI's OAuth and needs no API key."
    )


# --------------------------------------------------------------------------- #
# Provider interface                                                           #
# --------------------------------------------------------------------------- #

class LLMProvider:
    """Minimal chat interface: `.complete(system, user, max_tokens) -> str`."""

    name: str = "base"

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 64,
        timeout: float = 10.0,
    ) -> str:
        raise NotImplementedError


class ClaudeProvider(LLMProvider):
    def __init__(self, model: str = "claude-haiku-4-5") -> None:
        import anthropic  # lazy import
        self.name = f"claude:{model}"
        self.model = model
        self._client = anthropic.Anthropic(api_key=_load_anthropic_key())

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 64,
        timeout: float = 10.0,
    ) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            timeout=timeout,
        )
        for block in resp.content:
            if block.type == "text":
                return block.text
        return ""


class ClaudeCLIProvider(LLMProvider):
    """Invokes the local `claude` CLI as a subprocess.

    Uses the CLI's own OAuth auth (no API key needed), so it works when the
    direct API balance is exhausted. Intended for meta-loop / offline calls
    only: latency is seconds, not ms.
    """

    def __init__(self, model: str = "claude-opus-4-7") -> None:
        import shutil
        self.name = f"claude-cli:{model}"
        self.model = model
        self._binary = shutil.which("claude") or "claude"

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 64,  # ignored; CLI has its own limits
        timeout: float = 60.0,
    ) -> str:
        import subprocess
        # Disable all tools so we just get raw text.
        cmd = [
            self._binary, "--print",
            "--model", self.model,
            "--append-system-prompt", system,
            "--disallowedTools",
            "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Agent,Task,TaskCreate",
        ]
        try:
            proc = subprocess.run(
                cmd, input=user, capture_output=True, text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"claude CLI timed out after {timeout}s")
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI exited {proc.returncode}: {proc.stderr.strip()[:400]}"
            )
        return proc.stdout.strip()


class DeepSeekProvider(LLMProvider):
    """DeepSeek via OpenAI-compatible HTTP API.

    Endpoint: https://api.deepseek.com/v1/chat/completions
    Models: "deepseek-chat" (general), "deepseek-reasoner" (CoT).
    """

    BASE = "https://api.deepseek.com/v1/chat/completions"

    def __init__(self, model: str = "deepseek-chat") -> None:
        self.name = f"deepseek:{model}"
        self.model = model
        self._key = _load_deepseek_key()
        self._http = httpx.Client(timeout=15.0)

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 64,
        timeout: float = 10.0,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }
        r = self._http.post(
            self.BASE,
            json=payload,
            headers={"Authorization": f"Bearer {self._key}"},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    def close(self) -> None:
        self._http.close()


# --------------------------------------------------------------------------- #
# Factory                                                                       #
# --------------------------------------------------------------------------- #

def make_provider(name: Optional[str] = None, model: Optional[str] = None) -> LLMProvider:
    """Build a provider from env or args. `name` in {claude-cli, claude, deepseek}."""
    name = (name or os.environ.get("LLM_PROVIDER") or "claude-cli").lower()
    if name == "claude":
        return ClaudeProvider(model=model or os.environ.get("LLM_MODEL", "claude-haiku-4-5"))
    if name == "claude-cli":
        return ClaudeCLIProvider(model=model or os.environ.get("LLM_MODEL", "claude-opus-4-7"))
    if name == "deepseek":
        return DeepSeekProvider(model=model or os.environ.get("LLM_MODEL", "deepseek-chat"))
    raise ValueError(f"unknown provider: {name}")

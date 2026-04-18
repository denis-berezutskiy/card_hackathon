"""Ensemble agent with a rule-based gate.

Config shape (JSON):
    {
      "version": "v003-ensemble",
      "sub_agents": {
        "tight":  {"type": "heuristic", "params": {...}},
        "lag":    {"type": "heuristic", "params": {...}},
        "llm":    {"type": "llm", "provider": "claude-cli", "model": "claude-opus-4-7"}
      },
      "gate": {
        "rules": [
          {"when": "street == 'preflop'", "use": "tight"},
          {"when": "street in ('flop','turn') and pot >= 200", "use": "llm"},
          {"when": "eq_guess >= 0.55", "use": "lag"}
        ],
        "default": "tight"
      }
    }

Gate rules are tiny Python expressions evaluated against a safe context:
    street, pot, to_call, stack, eq_guess, opps, committed_frac, round
No imports, no attribute access; eval'd with __builtins__={} for safety.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..poker import parse_many, preflop_strength
from .base import Agent, MatchMemory
from .heuristic import HeuristicAgent
from .llm import LLMAgent

log = logging.getLogger(__name__)


SAFE_BUILTINS = {"min": min, "max": max, "abs": abs, "len": len}


def _build_sub_agent(spec: Dict[str, Any]) -> Agent:
    t = spec.get("type", "heuristic")
    if t == "heuristic":
        import inspect
        allowed = set(inspect.signature(HeuristicAgent.__init__).parameters) - {"self"}
        raw = spec.get("params") or {}
        clean = {k: v for k, v in raw.items() if k in allowed}
        dropped = set(raw) - set(clean)
        if dropped:
            log.warning("heuristic: dropped unknown params %s (allowed=%s)",
                        sorted(dropped), sorted(allowed))
        return HeuristicAgent(**clean)
    if t == "llm":
        from llm.provider import make_provider
        provider = make_provider(spec.get("provider"), spec.get("model"))
        return LLMAgent(
            provider=provider,
            system_prompt=spec.get("system_prompt"),
            timeout=float(spec.get("timeout", 4.0)),
            equity_iters=int(spec.get("equity_iters", 200)),
        )
    raise ValueError(f"unknown sub-agent type: {t}")


class EnsembleAgent(Agent):
    name = "ensemble"

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.version = config.get("version", "ensemble-dev")
        self.sub_agents: Dict[str, Agent] = {
            name: _build_sub_agent(spec)
            for name, spec in (config.get("sub_agents") or {}).items()
        }
        gate = config.get("gate") or {}
        self.rules: List[Dict[str, str]] = gate.get("rules") or []
        self.default_key: str = gate.get("default") or next(iter(self.sub_agents))
        self._last_gate: Optional[str] = None

        # Compile rule expressions once
        self._compiled = []
        for r in self.rules:
            try:
                self._compiled.append((compile(r["when"], "<gate>", "eval"), r["use"]))
            except Exception as e:
                log.warning("bad gate rule %r: %s", r, e)

    def on_hand_start(self, memory, round_num, participants):
        super().on_hand_start(memory, round_num, participants)
        for a in self.sub_agents.values():
            a.on_hand_start(memory, round_num, participants)

    def on_hand_end(self, memory):
        super().on_hand_end(memory)
        for a in self.sub_agents.values():
            a.on_hand_end(memory)

    def on_event(self, memory, event):
        super().on_event(memory, event)
        # Do NOT forward events to sub-agents: super() already updated opp model.

    def _gate_context(self, turn: Dict[str, Any], memory: MatchMemory) -> Dict[str, Any]:
        hole = parse_many(turn.get("hole_cards", []))
        board = turn.get("community") or []
        eq_guess = preflop_strength(hole) if len(hole) == 2 else 0.0
        stack = int(turn.get("stack", 0))
        pot = int(turn.get("pot", 0))
        to_call = int(turn.get("to_call", 0))
        opps = sum(1 for p in (turn.get("players") or [])
                   if p.get("status") == "active"
                   and p.get("username") != memory.my_username) or 1
        # Fraction of stack already committed (0 if no data)
        committed_frac = to_call / max(1, (stack + to_call))
        return {
            "street": turn.get("street", "preflop"),
            "board_len": len(board),
            "pot": pot,
            "to_call": to_call,
            "stack": stack,
            "eq_guess": eq_guess,
            "opps": opps,
            "committed_frac": committed_frac,
            "round": memory.current_round,
            "hands_seen": memory.hands_seen,
        }

    def _pick_sub_agent(self, ctx: Dict[str, Any]) -> str:
        for code, use in self._compiled:
            try:
                if eval(code, {"__builtins__": SAFE_BUILTINS}, ctx):
                    return use if use in self.sub_agents else self.default_key
            except Exception as e:
                log.debug("gate eval error %s on ctx=%s", e, ctx)
                continue
        return self.default_key

    def decide(self, turn: Dict[str, Any], memory: MatchMemory) -> Dict[str, Any]:
        ctx = self._gate_context(turn, memory)
        key = self._pick_sub_agent(ctx)
        self._last_gate = key
        sub = self.sub_agents[key]
        action = sub.decide(turn, memory)
        # Tag the last decision with which sub-agent fired
        if memory.decisions and memory.decisions[-1].get("agent") != "ensemble":
            memory.decisions[-1]["gate"] = key
            memory.decisions[-1]["version"] = self.version
        return action


def load_config(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def build_from_config_path(path: Path) -> EnsembleAgent:
    return EnsembleAgent(load_config(path))

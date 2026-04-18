"""LLM-backed agent.

Builds a PokerBench-style prompt from the turn message, asks the LLM for
the optimal action, parses the reply. Falls back to heuristic on timeout
or parse failure.

Prompt format is close to RZ412/PokerBench so that models trained or
evaluated against it perform well out of the box.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional

from llm.provider import LLMProvider
from ..poker import equity, parse_many, preflop_strength
from .base import Agent, MatchMemory, parse_valid_actions, safe_fallback_action
from .heuristic import HeuristicAgent

log = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a world-class poker strategist. Given a No Limit Texas Hold'em "
    "game scenario, you output the optimal action. "
    "Reply with a single action on ONE LINE only, in one of these formats:\n"
    "  fold\n  check\n  call\n  raise <amount>\n"
    "No prose, no explanation."
)


class LLMAgent(Agent):
    """Asks the LLM for each decision; falls back to heuristic on failure."""

    name = "llm"

    def __init__(
        self,
        provider: LLMProvider,
        fallback: Optional[Agent] = None,
        timeout: float = 4.0,
        equity_iters: int = 200,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.provider = provider
        self.fallback = fallback or HeuristicAgent()
        self.timeout = timeout
        self.equity_iters = equity_iters
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.name = f"llm({provider.name})"

    # ------------------------------------------------------------------ #
    # Prompting                                                           #
    # ------------------------------------------------------------------ #

    def build_prompt(self, turn: Dict[str, Any], memory: MatchMemory, eq: float) -> str:
        hole = turn.get("hole_cards", [])
        board = turn.get("community", [])
        players = turn.get("players", []) or []
        valid = turn.get("valid_actions", [])
        to_call = turn.get("to_call", 0)
        min_raise = turn.get("min_raise", 0)
        pot = turn.get("pot", 0)
        stack = turn.get("stack", 0)
        street = turn.get("street", "preflop")
        position = turn.get("position", "?")

        # Other-player action summary
        opp_lines = []
        for p in players:
            u = p.get("username")
            if u == memory.my_username:
                continue
            s = memory.opponent_model.stats(u)
            opp_lines.append(
                f"  {u}: stack={p.get('stack')} bet={p.get('street_bet')} "
                f"status={p.get('status')} [{s.summary()}]"
            )
        opp_block = "\n".join(opp_lines) if opp_lines else "  (none)"

        valid_block = ", ".join(valid)

        return (
            f"No Limit Texas Hold'em tournament hand.\n"
            f"Your position: {position} | Street: {street}\n"
            f"Your hole cards: {' '.join(hole)}\n"
            f"Board: {' '.join(board) if board else '(none)'}\n"
            f"Pot: {pot} | Your stack: {stack}\n"
            f"To call: {to_call} | Min raise-to: {min_raise}\n"
            f"Estimated equity vs active opponents: {eq:.1%}\n"
            f"Other players:\n{opp_block}\n"
            f"Legal actions: {valid_block}\n\n"
            f"Output your action on one line."
        )

    # ------------------------------------------------------------------ #
    # Parsing                                                             #
    # ------------------------------------------------------------------ #

    _ACTION_RE = re.compile(
        r"(?P<action>fold|check|call|raise|bet|all[-\s]?in)"
        r"(?:\s*(?:to\s+)?(?P<amount>\d+))?",
        re.IGNORECASE,
    )

    def parse_response(self, text: str, turn: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        actions = parse_valid_actions(turn.get("valid_actions", []))
        text = text.strip()
        m = self._ACTION_RE.search(text)
        if not m:
            return None
        act = m.group("action").lower().replace("-", "").replace(" ", "")
        amt = int(m.group("amount")) if m.group("amount") else 0

        if act == "fold" and actions["can_fold"]:
            return {"action": "fold", "amount": 0}
        if act == "check" and actions["can_check"]:
            return {"action": "check", "amount": 0}
        if act == "call" and actions["call_amount"]:
            return {"action": "call", "amount": actions["call_amount"]}
        if act in ("raise", "bet") and actions["can_raise"]:
            amt = max(actions["min_raise"], min(actions["max_raise"], amt or actions["min_raise"]))
            return {"action": "raise", "amount": amt}
        if act == "allin" and actions["can_raise"]:
            return {"action": "raise", "amount": actions["max_raise"]}
        # Action not legal — soft failure
        return None

    # ------------------------------------------------------------------ #
    # Entry point                                                         #
    # ------------------------------------------------------------------ #

    def decide(self, turn: Dict[str, Any], memory: MatchMemory) -> Dict[str, Any]:
        hole = parse_many(turn.get("hole_cards", []))
        board = parse_many(turn.get("community", []))
        street = turn.get("street", "preflop")
        players = turn.get("players") or []
        opps = max(1, sum(1 for p in players
                           if p.get("status") == "active"
                           and p.get("username") != memory.my_username) or 1)

        if len(hole) == 2 and street == "preflop" and not board:
            eq = preflop_strength(hole) ** (0.7 + 0.15 * opps)
        elif len(hole) == 2:
            eq = equity(hole, board, num_opponents=opps, iterations=self.equity_iters)
        else:
            eq = 0.0

        prompt = self.build_prompt(turn, memory, eq)

        try:
            t0 = time.time()
            reply = self.provider.complete(
                system=self.system_prompt, user=prompt, max_tokens=24, timeout=self.timeout,
            )
            dt = time.time() - t0
            log.debug("LLM reply in %.2fs: %r", dt, reply)
            action = self.parse_response(reply, turn)
        except Exception as e:
            log.warning("LLM call failed: %s", e)
            action = None
            dt = 0.0
            reply = ""

        if action is None:
            log.warning("LLM output invalid, falling back. raw=%r", reply)
            action = self.fallback.decide(turn, memory)

        memory.decisions.append({
            "round": memory.current_round, "street": street, "eq": round(eq, 3),
            "prompt": prompt, "reply": reply, "chosen": action,
            "llm_latency": round(dt, 3), "agent": self.name,
        })
        return action

"""Equity-based heuristic agent. Fast, no network calls."""

from __future__ import annotations

import logging
from typing import Any, Dict

from ..poker import equity, parse_many, preflop_strength
from .base import Agent, MatchMemory, parse_valid_actions, safe_fallback_action

log = logging.getLogger(__name__)


class HeuristicAgent(Agent):
    """Picks actions from hand equity vs remaining-player count.

    Thresholds are tuned for a 6-max tournament with moderate aggression.
    Decent baseline to beat when building stronger agents.
    """

    name = "heuristic"

    def __init__(
        self,
        equity_iters: int = 300,
        fold_thresh: float = 0.35,
        call_thresh: float = 0.50,
        raise_thresh: float = 0.65,
        shove_thresh: float = 0.82,
    ) -> None:
        self.equity_iters = equity_iters
        self.fold_thresh = fold_thresh
        self.call_thresh = call_thresh
        self.raise_thresh = raise_thresh
        self.shove_thresh = shove_thresh

    def decide(self, turn: Dict[str, Any], memory: MatchMemory) -> Dict[str, Any]:
        hole = parse_many(turn.get("hole_cards", []))
        board = parse_many(turn.get("community", []))
        to_call = int(turn.get("to_call", 0))
        pot = int(turn.get("pot", 0))
        stack = int(turn.get("stack", 0))
        street = turn.get("street", "preflop")
        actions = parse_valid_actions(turn.get("valid_actions", []))

        players = turn.get("players") or []
        opps = max(1, sum(1 for p in players
                           if p.get("status") == "active"
                           and p.get("username") != memory.my_username) or 1)

        # Estimate equity
        if len(hole) == 2 and street == "preflop" and not board:
            eq = preflop_strength(hole)
            # Adjust for number of opponents: more opponents -> weaker
            eq = eq ** (0.7 + 0.15 * opps)
        elif len(hole) == 2:
            eq = equity(hole, board, num_opponents=opps, iterations=self.equity_iters)
        else:
            return safe_fallback_action(turn)

        # Pot odds for calling
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0 else 0.0

        action = self._choose(
            eq, pot_odds, stack, pot, to_call, actions, aggression_mult=1.0
        )
        memory.decisions.append({
            "round": memory.current_round, "street": street, "eq": round(eq, 3),
            "pot_odds": round(pot_odds, 3), "to_call": to_call, "stack": stack,
            "chosen": action, "agent": self.name,
        })
        return action

    def _choose(self, eq, pot_odds, stack, pot, to_call, actions, aggression_mult=1.0):
        # Free check — mix small value bet on big equity
        if actions["can_check"] and to_call == 0:
            if eq >= self.raise_thresh and actions["can_raise"]:
                target = min(actions["max_raise"], max(actions["min_raise"], pot // 2 or actions["min_raise"]))
                return {"action": "raise", "amount": target}
            return {"action": "check", "amount": 0}

        # Facing a bet
        if eq >= self.shove_thresh and actions["can_raise"]:
            return {"action": "raise", "amount": actions["max_raise"]}

        if eq >= self.raise_thresh and actions["can_raise"]:
            # 2.5x pot-sized raise capped at max
            target = min(actions["max_raise"], max(actions["min_raise"], int(pot * 2.5) or actions["min_raise"]))
            return {"action": "raise", "amount": target}

        if eq >= max(self.call_thresh, pot_odds) and actions["call_amount"]:
            return {"action": "call", "amount": actions["call_amount"]}

        if actions["can_fold"]:
            return {"action": "fold", "amount": 0}

        return safe_fallback_action({"to_call": to_call})

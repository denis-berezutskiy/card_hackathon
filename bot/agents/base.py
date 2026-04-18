"""Agent interface: decide(turn) -> action dict."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from ..poker import OpponentModel


@dataclass
class MatchMemory:
    """State carried across hands within a single match."""
    my_username: str = ""
    opponent_model: OpponentModel = field(default_factory=OpponentModel)
    hands_seen: int = 0
    # Per-hand scratch
    current_round: int = 0
    participants: Set[str] = field(default_factory=set)
    # Log of every decision we make, for offline analysis
    decisions: List[Dict[str, Any]] = field(default_factory=list)


class Agent(ABC):
    """Pluggable strategy. `decide` must return `{"action": ..., "amount": ...}`."""

    name: str = "base"

    def on_hand_start(self, memory: MatchMemory, round_num: int, participants: Set[str]) -> None:
        memory.current_round = round_num
        memory.participants = set(participants)
        memory.opponent_model.start_hand(participants)

    def on_hand_end(self, memory: MatchMemory) -> None:
        memory.opponent_model.end_hand(memory.participants)
        memory.hands_seen += 1

    def on_event(self, memory: MatchMemory, event: Dict[str, Any]) -> None:
        """Called for every 'event' message (other players' actions)."""
        action = event.get("action")
        player = event.get("player")
        if not action or not player or player == memory.my_username:
            return
        street = event.get("street_context", "preflop")
        pot = event.get("pot", 0)
        facing_bet = pot > 0  # rough heuristic; dealer doesn't tell us explicitly
        memory.opponent_model.observe(
            username=player, street=street, action=action,
            facing_bet=facing_bet, is_blind_post=False,
        )

    @abstractmethod
    def decide(self, turn: Dict[str, Any], memory: MatchMemory) -> Dict[str, Any]:
        """Turn message in, action dict out."""


def parse_valid_actions(valid: List[str]) -> Dict[str, Any]:
    """Parse server-formatted valid_actions into structured caps.

    Examples:
        ["fold", "call 120", "raise 240-970"]
        ["check", "raise 40-1000"]
    """
    out = {"can_fold": False, "can_check": False, "call_amount": 0,
           "can_raise": False, "min_raise": 0, "max_raise": 0}
    for s in valid:
        s = s.strip()
        if s == "fold":
            out["can_fold"] = True
        elif s == "check":
            out["can_check"] = True
        elif s.startswith("call "):
            out["call_amount"] = int(s.split()[1])
        elif s.startswith("raise "):
            rng = s.split()[1]
            lo, hi = rng.split("-")
            out["can_raise"] = True
            out["min_raise"] = int(lo)
            out["max_raise"] = int(hi)
    return out


def safe_fallback_action(turn: Dict[str, Any]) -> Dict[str, Any]:
    """Never-fails fallback: check if possible, else fold."""
    if turn.get("to_call", 0) == 0:
        return {"action": "check", "amount": 0}
    return {"action": "fold", "amount": 0}

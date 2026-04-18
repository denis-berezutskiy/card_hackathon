"""Opponent modeling: per-player VPIP/PFR/aggression across a match."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Set


@dataclass
class OpponentStats:
    hands: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    bets_raises: int = 0
    calls: int = 0
    folds_to_bet: int = 0
    bets_faced: int = 0

    @property
    def vpip(self) -> float:
        return self.vpip_hands / self.hands if self.hands else 0.0

    @property
    def pfr(self) -> float:
        return self.pfr_hands / self.hands if self.hands else 0.0

    @property
    def aggression(self) -> float:
        d = self.bets_raises + self.calls
        return self.bets_raises / d if d else 0.5

    @property
    def fold_to_bet(self) -> float:
        return self.folds_to_bet / self.bets_faced if self.bets_faced else 0.5

    def summary(self) -> str:
        return (
            f"hands={self.hands} vpip={self.vpip:.0%} pfr={self.pfr:.0%} "
            f"afq={self.aggression:.0%} f2b={self.fold_to_bet:.0%}"
        )


class OpponentModel:
    """Per-username action-frequency tracker."""

    def __init__(self) -> None:
        self._stats: Dict[str, OpponentStats] = {}
        self._voluntary: Set[str] = set()
        self._raised_preflop: Set[str] = set()

    def _get(self, username: str) -> OpponentStats:
        return self._stats.setdefault(username, OpponentStats())

    def start_hand(self, participants: Set[str]) -> None:
        self._voluntary = set()
        self._raised_preflop = set()
        for u in participants:
            self._get(u)

    def end_hand(self, participants: Set[str]) -> None:
        for u in participants:
            s = self._get(u)
            s.hands += 1
            if u in self._voluntary:
                s.vpip_hands += 1
            if u in self._raised_preflop:
                s.pfr_hands += 1

    def observe(
        self,
        username: str,
        street: str,
        action: str,
        facing_bet: bool,
        is_blind_post: bool = False,
    ) -> None:
        if is_blind_post:
            return
        s = self._get(username)
        if action in ("call", "raise"):
            if street == "preflop":
                self._voluntary.add(username)
                if action == "raise":
                    self._raised_preflop.add(username)
        if action == "raise":
            s.bets_raises += 1
        elif action == "call":
            s.calls += 1
        elif action == "fold" and facing_bet:
            s.folds_to_bet += 1
        if facing_bet:
            s.bets_faced += 1

    def stats(self, username: str) -> OpponentStats:
        return self._get(username)

    def all_stats(self) -> Dict[str, OpponentStats]:
        return dict(self._stats)

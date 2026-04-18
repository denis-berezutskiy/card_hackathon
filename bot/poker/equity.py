"""Monte Carlo equity — win probability of hole vs. N random opponents."""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

from .cards import Card, FULL_DECK
from .hand_rank import rank_hand


def equity(
    hole: Sequence[Card],
    board: Sequence[Card] = (),
    num_opponents: int = 1,
    iterations: int = 500,
    dead: Sequence[Card] = (),
    rng: Optional[random.Random] = None,
) -> float:
    """Win prob (ties counted as share). Hold'em: 2 hole + 5 board."""
    if rng is None:
        rng = random
    hole = list(hole)
    board = list(board)
    dead_set = set(hole) | set(board) | set(dead)
    pool = [c for c in FULL_DECK if c not in dead_set]
    board_needed = 5 - len(board)

    wins = 0.0
    for _ in range(iterations):
        rng.shuffle(pool)
        idx = 0
        opp_hands = []
        for _ in range(num_opponents):
            opp_hands.append([pool[idx], pool[idx + 1]])
            idx += 2
        full_board = board + pool[idx:idx + board_needed]

        my = rank_hand(hole + full_board)
        opp_ranks = [rank_hand(oh + full_board) for oh in opp_hands]
        best = max(opp_ranks) if opp_ranks else (-1,)
        if my > best:
            wins += 1.0
        elif my == best:
            tied = 1 + sum(1 for r in opp_ranks if r == my)
            wins += 1.0 / tied
    return wins / iterations


def preflop_strength(hole: Sequence[Card]) -> float:
    """Normalized 0..1 hand strength using Chen-ish formula (fast, no sims)."""
    if len(hole) != 2:
        return 0.0
    (ra, sa), (rb, sb) = sorted(hole, key=lambda c: c[0], reverse=True)
    suited = sa == sb
    if ra == rb:  # pair
        score = {14: 20, 13: 16, 12: 14, 11: 12, 10: 10}.get(ra, max(5, ra))
    else:
        score = {14: 10, 13: 8, 12: 7, 11: 6, 10: 5}.get(ra, ra / 2)
        score += rb / 2
        if suited:
            score += 2
        gap = ra - rb - 1
        if gap == 0:
            score += 1
        elif gap == 1:
            score += 0.5
        elif gap >= 4:
            score -= 2
    return max(0.0, min(1.0, score / 22.0))

"""Fast 5/7-card poker hand ranking.

Returns a tuple where higher tuples beat lower under Python comparison.
Category 0=HIGH_CARD ... 8=STRAIGHT_FLUSH.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Sequence, Tuple

from .cards import Card

HIGH_CARD = 0
PAIR = 1
TWO_PAIR = 2
THREE_OF_A_KIND = 3
STRAIGHT = 4
FLUSH = 5
FULL_HOUSE = 6
FOUR_OF_A_KIND = 7
STRAIGHT_FLUSH = 8

Rank5 = Tuple[int, ...]


def _straight_high(ranks: Sequence[int]) -> int:
    """Given sorted-desc unique ranks, return top of straight or 0."""
    r = list(ranks)
    if 14 in r:
        r.append(1)  # wheel: A can be low
    r = sorted(set(r), reverse=True)
    run = 1
    for i in range(len(r) - 1):
        if r[i] - 1 == r[i + 1]:
            run += 1
            if run >= 5:
                return r[i - 3]
        else:
            run = 1
    return 0


def rank_5(cards: Sequence[Card]) -> Rank5:
    assert len(cards) == 5
    ranks = sorted((c[0] for c in cards), reverse=True)
    suits = [c[1] for c in cards]
    counts = Counter(ranks)
    by_count = sorted(counts.items(), key=lambda x: (-x[1], -x[0]))
    flush = len(set(suits)) == 1
    s_high = _straight_high(ranks)

    if flush and s_high:
        return (STRAIGHT_FLUSH, s_high)
    if by_count[0][1] == 4:
        quad = by_count[0][0]
        kicker = max(r for r in ranks if r != quad)
        return (FOUR_OF_A_KIND, quad, kicker)
    if by_count[0][1] == 3 and by_count[1][1] >= 2:
        return (FULL_HOUSE, by_count[0][0], by_count[1][0])
    if flush:
        return (FLUSH, *ranks)
    if s_high:
        return (STRAIGHT, s_high)
    if by_count[0][1] == 3:
        trips = by_count[0][0]
        kickers = sorted((r for r in ranks if r != trips), reverse=True)[:2]
        return (THREE_OF_A_KIND, trips, *kickers)
    if by_count[0][1] == 2 and by_count[1][1] == 2:
        hp, lp = sorted([by_count[0][0], by_count[1][0]], reverse=True)
        kicker = max(r for r in ranks if r != hp and r != lp)
        return (TWO_PAIR, hp, lp, kicker)
    if by_count[0][1] == 2:
        pair = by_count[0][0]
        kickers = sorted((r for r in ranks if r != pair), reverse=True)[:3]
        return (PAIR, pair, *kickers)
    return (HIGH_CARD, *ranks)


def rank_hand(cards: Sequence[Card]) -> Rank5:
    """Best 5-card rank from any 5..7 cards."""
    n = len(cards)
    if n == 5:
        return rank_5(cards)
    if n < 5:
        raise ValueError("need at least 5 cards")
    best = None
    for combo in combinations(cards, 5):
        r = rank_5(combo)
        if best is None or r > best:
            best = r
    return best  # type: ignore


_CATEGORY_NAMES = {
    HIGH_CARD: "High Card", PAIR: "Pair", TWO_PAIR: "Two Pair",
    THREE_OF_A_KIND: "Three of a Kind", STRAIGHT: "Straight", FLUSH: "Flush",
    FULL_HOUSE: "Full House", FOUR_OF_A_KIND: "Four of a Kind",
    STRAIGHT_FLUSH: "Straight Flush",
}


def category_name(rank: Rank5) -> str:
    return _CATEGORY_NAMES[rank[0]]

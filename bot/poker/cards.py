"""Card string parsing.

Server sends cards as two-char strings: rank + suit, e.g. "Ah" (ace of hearts),
"Td" (ten of diamonds), "2c" (two of clubs), "Ks" (king of spades).

We convert to (rank_int, suit_int) tuples where rank is 2..14 (A=14) and
suit is 0..3 (c,d,h,s). This is the representation used everywhere else
in the bot.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

Card = Tuple[int, int]  # (rank 2..14, suit 0..3)

_RANK = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
         "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
_SUIT = {"c": 0, "d": 1, "h": 2, "s": 3}
_RANK_INV = {v: k for k, v in _RANK.items()}
_SUIT_INV = {v: k for k, v in _SUIT.items()}


def parse(s: str) -> Card:
    if len(s) != 2:
        raise ValueError(f"bad card: {s!r}")
    r, u = s[0].upper(), s[1].lower()
    return (_RANK[r], _SUIT[u])


def parse_many(cards: Iterable[str]) -> List[Card]:
    return [parse(c) for c in cards]


def fmt(c: Card) -> str:
    return _RANK_INV[c[0]] + _SUIT_INV[c[1]]


FULL_DECK: List[Card] = [(r, s) for s in range(4) for r in range(2, 15)]

"""Smoke tests: cards, hand ranking, equity, agents.

Run: python3.11 -m pytest tests/ -v
"""

import random

import pytest

from bot.poker.cards import parse, parse_many, fmt
from bot.poker.hand_rank import (
    rank_5, rank_hand, HIGH_CARD, PAIR, FLUSH, FULL_HOUSE, STRAIGHT_FLUSH,
)
from bot.poker.equity import equity, preflop_strength
from bot.poker.opponent import OpponentModel
from bot.agents import HeuristicAgent, MatchMemory, parse_valid_actions


# --- cards ---

def test_parse_roundtrip():
    for s in ["Ah", "Kd", "Tc", "2s", "9h"]:
        assert fmt(parse(s)) == s


def test_parse_invalid():
    with pytest.raises(KeyError):
        parse("Xy")


# --- hand rank ---

def test_straight_flush_beats_quads():
    sf = parse_many(["Ts", "Js", "Qs", "Ks", "As"])
    quads = parse_many(["Ah", "Ad", "Ac", "As", "Kh"])
    assert rank_5(sf)[0] == STRAIGHT_FLUSH
    assert rank_5(sf) > rank_5(quads)


def test_wheel_is_straight():
    wheel = parse_many(["As", "2h", "3d", "4c", "5s"])
    r = rank_5(wheel)
    assert r[0] == 4  # STRAIGHT
    assert r[1] == 5  # high card of wheel


def test_rank_7_matches_brute_force():
    from itertools import combinations
    random.seed(1)
    deck = parse_many([r + s for r in "23456789TJQKA" for s in "cdhs"])
    for _ in range(20):
        random.shuffle(deck)
        hand = deck[:7]
        fast = rank_hand(hand)
        slow = max(rank_5(list(c)) for c in combinations(hand, 5))
        assert fast == slow


# --- equity ---

def test_aa_vs_random_heads_up():
    random.seed(0)
    aa = parse_many(["Ah", "As"])
    eq = equity(aa, [], num_opponents=1, iterations=800)
    assert 0.82 < eq < 0.90


def test_72o_vs_random():
    random.seed(0)
    hand = parse_many(["7h", "2c"])
    eq = equity(hand, [], num_opponents=1, iterations=800)
    assert eq < 0.40  # weak hand


def test_preflop_strength_orders():
    assert preflop_strength(parse_many(["Ah", "As"])) > \
        preflop_strength(parse_many(["Kh", "Kd"]))
    assert preflop_strength(parse_many(["Ah", "Kh"])) > \
        preflop_strength(parse_many(["7h", "2c"]))


# --- parse_valid_actions ---

def test_parse_valid_with_call():
    caps = parse_valid_actions(["fold", "call 120", "raise 240-970"])
    assert caps["can_fold"] and caps["call_amount"] == 120
    assert caps["can_raise"] and caps["min_raise"] == 240 and caps["max_raise"] == 970


def test_parse_valid_with_check():
    caps = parse_valid_actions(["check", "raise 40-1000"])
    assert caps["can_check"] and not caps["call_amount"]
    assert caps["min_raise"] == 40 and caps["max_raise"] == 1000


# --- heuristic agent ---

def test_heuristic_folds_weak():
    random.seed(0)
    agent = HeuristicAgent(equity_iters=50)
    memory = MatchMemory(my_username="me")
    turn = {
        "turn_id": 1, "street": "preflop",
        "hole_cards": ["7h", "2c"], "community": [],
        "pot": 30, "stack": 1000, "to_call": 100,
        "position": "BB",
        "players": [
            {"username": "me", "status": "active", "stack": 1000},
            {"username": "opp", "status": "active", "stack": 1000},
        ],
        "valid_actions": ["fold", "call 100", "raise 200-1000"],
        "min_raise": 200,
    }
    result = agent.decide(turn, memory)
    assert result["action"] == "fold"


def test_heuristic_raises_monster():
    random.seed(0)
    agent = HeuristicAgent(equity_iters=100)
    memory = MatchMemory(my_username="me")
    turn = {
        "turn_id": 1, "street": "flop",
        "hole_cards": ["Ah", "As"], "community": ["Ac", "Kd", "2c"],
        "pot": 60, "stack": 1000, "to_call": 0,
        "position": "BTN",
        "players": [
            {"username": "me", "status": "active", "stack": 1000},
            {"username": "opp", "status": "active", "stack": 1000},
        ],
        "valid_actions": ["check", "raise 20-1000"],
        "min_raise": 20,
    }
    result = agent.decide(turn, memory)
    assert result["action"] == "raise"


# --- opponent model ---

def test_opponent_model_tracks_vpip():
    m = OpponentModel()
    users = {"opp"}
    for i in range(4):
        m.start_hand(users)
        if i < 3:
            m.observe("opp", "preflop", "call", facing_bet=True)
        else:
            m.observe("opp", "preflop", "fold", facing_bet=True)
        m.end_hand(users)
    s = m.stats("opp")
    assert s.hands == 4
    assert s.vpip_hands == 3
    assert abs(s.vpip - 0.75) < 1e-9

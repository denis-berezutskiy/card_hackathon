"""Heads-up round-robin league across registry configs.

Each pair plays N matches; Elo updated from match outcomes. Writes
scoreboard to registry/scoreboard.json and per-match rows to
artifacts/league_<ts>/.

Usage:
    python3.11 -m orchestrator.league \
        --configs registry/v000-tight.json registry/v001-lag.json \
        --matches-per-pair 4 --starting-stack 1000
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrator.run_match import run_match

log = logging.getLogger("league")

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY = REPO_ROOT / "registry"
SCOREBOARD = REGISTRY / "scoreboard.json"


def _load_scoreboard() -> Dict[str, Any]:
    if SCOREBOARD.exists():
        return json.loads(SCOREBOARD.read_text())
    return {"versions": {}, "matches": []}


def _save_scoreboard(sb: Dict[str, Any]) -> None:
    SCOREBOARD.parent.mkdir(parents=True, exist_ok=True)
    SCOREBOARD.write_text(json.dumps(sb, indent=2))


def _ensure_entry(sb: Dict[str, Any], version: str, cfg_path: str) -> Dict[str, Any]:
    v = sb["versions"].get(version)
    if v is None:
        v = {
            "version": version, "config": cfg_path,
            "elo": 1500.0, "wins": 0, "losses": 0, "matches": 0,
            "pb_score": None, "notes": "",
        }
        sb["versions"][version] = v
    return v


def _elo_update(ra: float, rb: float, score_a: float, k: float = 32.0) -> Tuple[float, float]:
    """Standard Elo: score_a in [0,1]."""
    ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
    ra_new = ra + k * (score_a - ea)
    rb_new = rb + k * ((1 - score_a) - (1 - ea))
    return ra_new, rb_new


def play_pair(
    cfg_a: Path, cfg_b: Path,
    matches: int,
    ws_port_base: int = 9000,
    spec_port_base: int = 8765,
    starting_stack: int = 1000,
    tournament_timeout: float = 180.0,
    artifacts_root: Path = REPO_ROOT / "artifacts",
) -> List[Dict[str, Any]]:
    va = json.loads(cfg_a.read_text())["version"]
    vb = json.loads(cfg_b.read_text())["version"]
    out: List[Dict[str, Any]] = []

    for i in range(matches):
        # Alternate seats to cancel position bias
        if i % 2 == 0:
            bots = [
                {"team": f"A_{va}"[:32], "agent": "ensemble",
                 "config": str(cfg_a), "version": va},
                {"team": f"B_{vb}"[:32], "agent": "ensemble",
                 "config": str(cfg_b), "version": vb},
            ]
        else:
            bots = [
                {"team": f"A_{vb}"[:32], "agent": "ensemble",
                 "config": str(cfg_b), "version": vb},
                {"team": f"B_{va}"[:32], "agent": "ensemble",
                 "config": str(cfg_a), "version": va},
            ]

        t0 = time.time()
        result = run_match(
            bots=bots,
            ws_port=ws_port_base,
            spectator_port=spec_port_base,
            invite=f"LEAGUE-{int(time.time()*1000) % 100000}",
            starting_stack=starting_stack,
            tournament_timeout=tournament_timeout,
            artifacts_root=artifacts_root,
        )
        dt = time.time() - t0
        winner_user = (result.get("winner") or "").lower()
        # Map the winner username (registered as lowercased team name) back to version
        def _map_user_to_version(username: str) -> str:
            for b in bots:
                if b["team"].lower() == username:
                    return b["version"]
            return ""

        winner_version = _map_user_to_version(winner_user)
        row = {
            "pair": [va, vb], "match_index": i, "winner": winner_version,
            "match_id": result.get("match_id"), "duration_sec": round(dt, 1),
            "error": result.get("error"),
        }
        out.append(row)
        log.info("match %s [%s vs %s] -> winner=%s (%.1fs)",
                 result.get("match_id"), va, vb, winner_version or "?", dt)
    return out


def run_league(
    configs: List[Path],
    matches_per_pair: int,
    starting_stack: int = 1000,
    tournament_timeout: float = 180.0,
    ws_port: int = 9000,
    spec_port: int = 8765,
    k_factor: float = 32.0,
) -> Dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    art_root = REPO_ROOT / "artifacts" / f"league_{ts}"
    art_root.mkdir(parents=True, exist_ok=True)

    sb = _load_scoreboard()
    for cfg in configs:
        v = json.loads(cfg.read_text())["version"]
        _ensure_entry(sb, v, str(cfg))

    pairs = list(itertools.combinations(configs, 2))
    all_rows: List[Dict[str, Any]] = []

    log.info("league: %d candidates, %d pairs, %d matches each => %d matches",
             len(configs), len(pairs), matches_per_pair,
             len(pairs) * matches_per_pair)

    for cfg_a, cfg_b in pairs:
        rows = play_pair(
            cfg_a, cfg_b, matches=matches_per_pair,
            ws_port_base=ws_port, spec_port_base=spec_port,
            starting_stack=starting_stack,
            tournament_timeout=tournament_timeout,
            artifacts_root=art_root,
        )
        all_rows.extend(rows)

        va = json.loads(cfg_a.read_text())["version"]
        vb = json.loads(cfg_b.read_text())["version"]
        a_entry = sb["versions"][va]
        b_entry = sb["versions"][vb]
        for r in rows:
            if r.get("error") or not r.get("winner"):
                continue
            if r["winner"] == va:
                score_a = 1.0
                a_entry["wins"] += 1
                b_entry["losses"] += 1
            else:
                score_a = 0.0
                a_entry["losses"] += 1
                b_entry["wins"] += 1
            a_entry["matches"] += 1
            b_entry["matches"] += 1
            a_entry["elo"], b_entry["elo"] = _elo_update(
                a_entry["elo"], b_entry["elo"], score_a, k=k_factor,
            )
        _save_scoreboard(sb)  # persist progress

    sb.setdefault("matches", []).extend(all_rows)
    _save_scoreboard(sb)

    # Print summary
    ranked = sorted(
        [v for v in sb["versions"].values() if v["matches"] > 0],
        key=lambda x: x["elo"], reverse=True,
    )
    summary_path = art_root / "league_summary.json"
    summary_path.write_text(json.dumps({
        "timestamp": ts, "configs": [str(c) for c in configs],
        "matches_per_pair": matches_per_pair, "rows": all_rows,
        "ranked": ranked,
    }, indent=2))
    return {"ranked": ranked, "rows": all_rows, "summary_path": str(summary_path)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True,
                   help="registry/*.json config paths")
    p.add_argument("--matches-per-pair", type=int, default=4)
    p.add_argument("--starting-stack", type=int, default=1000)
    p.add_argument("--tournament-timeout", type=float, default=180.0)
    p.add_argument("--ws-port", type=int, default=9000)
    p.add_argument("--spec-port", type=int, default=8765)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    configs = [Path(c) for c in args.configs]
    result = run_league(
        configs=configs,
        matches_per_pair=args.matches_per_pair,
        starting_stack=args.starting_stack,
        tournament_timeout=args.tournament_timeout,
        ws_port=args.ws_port,
        spec_port=args.spec_port,
    )
    print("=" * 60)
    print("LEAGUE RESULTS")
    print("=" * 60)
    for i, v in enumerate(result["ranked"], 1):
        print(f"{i}. {v['version']:<22} elo={v['elo']:7.1f} "
              f"w-l={v['wins']}-{v['losses']} matches={v['matches']}")
    print(f"\nSummary: {result['summary_path']}")


if __name__ == "__main__":
    main()

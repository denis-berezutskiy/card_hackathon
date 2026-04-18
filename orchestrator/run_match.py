"""Run a full local match.

Starts the poker-moker dealer, spawns N bot clients, waits for the
tournament to finish, prints the winner, and saves artifacts.

Bots are described by a simple config (list of dicts):
    {
      "team": "HeuBotA", "agent": "heuristic",
      "version": "baseline-v1"
    },
    {
      "team": "LLMBot", "agent": "llm", "provider": "deepseek",
      "model": "deepseek-chat", "version": "llm-v1"
    }

All artifacts land under artifacts_dir/<match_id>/:
    dealer.log                — dealer stdout
    bot_<team>.stdout         — each bot's stdout
    bot_<team>.json           — each bot's in-match artifact (decisions, opp stats)
    match.json                — roll-up: winner, standings, bot configs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

log = logging.getLogger("orchestrator")

REPO_ROOT = Path(__file__).resolve().parent.parent
# poker-moker is the hackathon server (https://github.com/rsboarder/poker-moker).
# Clone it as a sibling of this repo, or override with POKER_MOKER_PATH.
POKER_MOKER = Path(os.environ.get("POKER_MOKER_PATH", str(REPO_ROOT.parent / "poker-moker")))
DEALER_BOT = POKER_MOKER / "dealer" / "dealer_bot.py"
REG_FILE = POKER_MOKER / "dealer" / "registrations.json"


# --------------------------------------------------------------------------- #
# Dealer control                                                               #
# --------------------------------------------------------------------------- #

def write_registrations(code: str) -> None:
    """Prepare registrations.json so dealer accepts our invite code."""
    payload = {
        "tournament_code": code,
        "tournament_name": "Local Match",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "players": [],
    }
    REG_FILE.write_text(json.dumps(payload, indent=2))
    log.info("wrote %s (code=%s)", REG_FILE, code)


def start_dealer(
    ws_port: int,
    spectator_port: int,
    starting_stack: int,
    log_path: Path,
    action_timeout: float,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.update({
        "WS_PORT": str(ws_port),
        "SPECTATOR_PORT": str(spectator_port),
        "STARTING_STACK": str(starting_stack),
        "ACTION_TIMEOUT_SECONDS": str(action_timeout),
        # Empty Telegram config -> dealer runs WS-only (TG_CONFIGURED=False)
        "DEALER_BOT_TOKEN": "",
        "MAIN_GROUP_ID": "0",
    })
    log.info("starting dealer on ws://localhost:%d (spectator :%d)", ws_port, spectator_port)
    f = log_path.open("w")
    proc = subprocess.Popen(
        [sys.executable, str(DEALER_BOT)],
        cwd=str(POKER_MOKER),
        env=env,
        stdout=f,
        stderr=subprocess.STDOUT,
    )
    return proc


def wait_ws_ready(spectator_url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{spectator_url}/state", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"dealer not ready after {timeout}s")


def wait_players_connected(
    spectator_url: str, expected: int, timeout: float = 30.0
) -> List[str]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            state = httpx.get(f"{spectator_url}/state", timeout=2.0).json()
            connected = state.get("ws_players", [])
            if len(connected) >= expected:
                return connected
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"only {len(connected)} bots connected, expected {expected}")


def trigger_start(spectator_url: str) -> Dict[str, Any]:
    r = httpx.post(f"{spectator_url}/startgame", timeout=5.0)
    data = r.json()
    log.info("startgame: %s", data)
    if not data.get("ok"):
        raise RuntimeError(f"startgame failed: {data}")
    return data


def wait_tournament_over(
    spectator_url: str, timeout: float = 900.0
) -> Dict[str, Any]:
    deadline = time.time() + timeout
    last_round = -1
    while time.time() < deadline:
        try:
            state = httpx.get(f"{spectator_url}/state", timeout=2.0).json()
            rn = state.get("round_number", 0)
            if rn != last_round:
                log.info(
                    "round=%d pot=%s state=%s",
                    rn, state.get("pot"), state.get("game_state"),
                )
                last_round = rn
            if state.get("game_state") == "tournament_over":
                return state
        except Exception as e:
            log.debug("state poll error: %s", e)
        time.sleep(1.0)
    raise RuntimeError("tournament did not finish in time")


# --------------------------------------------------------------------------- #
# Bot spawning                                                                 #
# --------------------------------------------------------------------------- #

def spawn_bot(
    cfg: Dict[str, Any],
    ws_url: str,
    invite: str,
    artifacts_dir: Path,
    match_dir: Path,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.update({
        "WS_URL": ws_url,
        "TEAM_NAME": cfg["team"],
        "INVITE_CODE": invite,
        "AGENT": cfg.get("agent", "heuristic"),
        "ARTIFACTS_DIR": str(artifacts_dir),
        "AGENT_VERSION": cfg.get("version", "dev"),
        "LOG_LEVEL": cfg.get("log_level", "INFO"),
        "PYTHONPATH": str(REPO_ROOT),
    })
    if cfg.get("provider"):
        env["LLM_PROVIDER"] = cfg["provider"]
    if cfg.get("model"):
        env["LLM_MODEL"] = cfg["model"]
    if cfg.get("config"):
        env["AGENT_CONFIG"] = cfg["config"]
        env["AGENT"] = "ensemble"

    out_path = match_dir / f"bot_{cfg['team']}.stdout"
    f = out_path.open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "bot.run"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=f,
        stderr=subprocess.STDOUT,
    )
    log.info("spawned bot %s (pid=%d, agent=%s)",
             cfg["team"], proc.pid, cfg.get("agent", "heuristic"))
    return proc


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #

def run_match(
    bots: List[Dict[str, Any]],
    ws_port: int = 9000,
    spectator_port: int = 8765,
    invite: str = "POKER-LOCAL",
    starting_stack: int = 1000,
    action_timeout: float = 5.0,
    artifacts_root: Path = REPO_ROOT / "artifacts",
    tournament_timeout: float = 900.0,
) -> Dict[str, Any]:
    match_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    match_dir = artifacts_root / match_id
    match_dir.mkdir(parents=True, exist_ok=True)
    log.info("match_id=%s dir=%s", match_id, match_dir)

    write_registrations(invite)

    spectator_url = f"http://localhost:{spectator_port}"
    ws_url = f"ws://localhost:{ws_port}"

    dealer = start_dealer(
        ws_port=ws_port,
        spectator_port=spectator_port,
        starting_stack=starting_stack,
        log_path=match_dir / "dealer.log",
        action_timeout=action_timeout,
    )

    bot_procs: List[subprocess.Popen] = []
    result: Dict[str, Any] = {
        "match_id": match_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "bots": bots,
        "starting_stack": starting_stack,
        "ws_port": ws_port,
        "spectator_port": spectator_port,
        "invite": invite,
    }

    try:
        wait_ws_ready(spectator_url, timeout=15.0)
        log.info("dealer is up")

        # Spawn bots
        for cfg in bots:
            bot_procs.append(spawn_bot(cfg, ws_url, invite, artifacts_root, match_dir))
            time.sleep(0.2)  # small stagger

        # Wait for registrations
        connected = wait_players_connected(spectator_url, expected=len(bots), timeout=30.0)
        log.info("connected: %s", connected)

        # Start the match
        trigger_start(spectator_url)

        # Wait for tournament_over
        final = wait_tournament_over(spectator_url, timeout=tournament_timeout)
        result["winner"] = final.get("winner")
        result["final_state"] = {
            "round_number": final.get("round_number"),
            "players": final.get("players"),
        }
        log.info("winner: %s", result["winner"])

    except Exception as e:
        log.exception("match failed: %s", e)
        result["error"] = str(e)

    finally:
        result["ended_at"] = datetime.now(timezone.utc).isoformat()

        # Stop the dealer first: on happy path bots are already exiting after
        # `tournament_over`; on timeout path the WS close makes them fall
        # through their `finally` and flush artifacts.
        log.info("stopping dealer")
        dealer.send_signal(signal.SIGTERM)
        try:
            dealer.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            dealer.kill()

        # Now wait for bots to flush their artifacts.
        log.info("waiting for bots to exit...")
        bot_deadline = time.time() + 20.0
        for p in bot_procs:
            remaining = max(0.1, bot_deadline - time.time())
            try:
                p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                log.warning("killing stubborn bot pid=%d", p.pid)
                p.kill()

        # Collect bot artifacts into the match dir
        collected: List[str] = []
        for cfg in bots:
            team = cfg["team"]
            matches = sorted(artifacts_root.glob(f"*_{team}.json"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                dst = match_dir / f"bot_{team}.json"
                shutil.copy(matches[0], dst)
                collected.append(str(dst))
        result["bot_artifacts"] = collected

        # Summary
        summary_path = match_dir / "match.json"
        summary_path.write_text(json.dumps(result, indent=2, default=str))
        log.info("summary written: %s", summary_path)

    return result


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

DEFAULT_BOTS: List[Dict[str, Any]] = [
    {"team": "HeuA", "agent": "heuristic", "version": "heuristic-v1"},
    {"team": "HeuB", "agent": "heuristic", "version": "heuristic-v1"},
    {"team": "HeuC", "agent": "heuristic", "version": "heuristic-v1"},
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run a local poker match")
    p.add_argument("--bots", help="JSON file with bot config list")
    p.add_argument("--preset", choices=["heuristic-3", "mixed-4", "llm-vs-heuristic"],
                   default="heuristic-3")
    p.add_argument("--ws-port", type=int, default=9000)
    p.add_argument("--spectator-port", type=int, default=8765)
    p.add_argument("--starting-stack", type=int, default=1000)
    p.add_argument("--action-timeout", type=float, default=5.0)
    p.add_argument("--tournament-timeout", type=float, default=900.0)
    p.add_argument("--artifacts-dir", default=str(REPO_ROOT / "artifacts"))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.bots:
        bots = json.loads(Path(args.bots).read_text())
    else:
        bots = {
            "heuristic-3": DEFAULT_BOTS,
            "mixed-4": [
                {"team": "HeuA", "agent": "heuristic", "version": "heu-v1"},
                {"team": "HeuB", "agent": "heuristic", "version": "heu-v1"},
                {"team": "HeuC", "agent": "heuristic", "version": "heu-v1"},
                {"team": "LLMx", "agent": "llm", "provider": "deepseek",
                 "model": "deepseek-chat", "version": "llm-ds-v1"},
            ],
            "llm-vs-heuristic": [
                {"team": "Heu", "agent": "heuristic", "version": "heu-v1"},
                {"team": "LLMx", "agent": "llm", "provider": "deepseek",
                 "model": "deepseek-chat", "version": "llm-ds-v1"},
            ],
        }[args.preset]

    result = run_match(
        bots=bots,
        ws_port=args.ws_port,
        spectator_port=args.spectator_port,
        invite="POKER-LOCAL",
        starting_stack=args.starting_stack,
        action_timeout=args.action_timeout,
        artifacts_root=Path(args.artifacts_dir),
        tournament_timeout=args.tournament_timeout,
    )

    print("=" * 60)
    print(f"Match ID: {result['match_id']}")
    print(f"Winner:   {result.get('winner', 'N/A')}")
    print(f"Artifacts: {result['match_id']}/match.json")
    print("=" * 60)


if __name__ == "__main__":
    main()

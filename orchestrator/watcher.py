"""Watcher: periodically propose + validate mutations, promote winners.

Runs beside the live bot. Every `--interval` seconds it:
  1. Reads the most recent final/ artifact for live hands & leak hints.
  2. Calls Claude (CLI) to propose a small mutation of the current FINAL config.
  3. Runs ONE local heads-up validation match: candidate vs the incumbent.
  4. If the candidate wins (or the incumbent errors), writes it to FINAL.json.
     Otherwise keeps the current FINAL untouched.

The live bot reloads FINAL.json automatically between hands (see bot/run.py).

Usage:
    python3.11 -m orchestrator.watcher --interval 300 --final registry/FINAL.json

Safety:
  - Always keeps a rolling backup at registry/FINAL.prev.json
  - Never promotes a config that fails to parse or fails to build an agent
  - `Ctrl-C` exits cleanly without touching FINAL.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bot.agents import build_from_config_path  # validation
from orchestrator.improve import propose_mutations, collect_leak_hints
from orchestrator.run_match import run_match

log = logging.getLogger("watcher")

REGISTRY = REPO_ROOT / "registry"
FINAL = REGISTRY / "FINAL.json"
FINAL_PREV = REGISTRY / "FINAL.prev.json"
LIVE_ART_DIR = REPO_ROOT / "artifacts" / "final"
CANDIDATE_DIR = REGISTRY / "candidates"


def _safe_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        log.warning("could not load %s: %s", path, e)
        return None


def _latest_artifact(dir_: Path) -> Optional[Path]:
    if not dir_.exists():
        return None
    # Prefer the rolling live snapshot if present — it's updated every hand.
    live = dir_ / "live.json"
    if live.exists():
        return live
    files = sorted(
        [p for p in dir_.glob("*.json") if p.name != "live.json.tmp"],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    return files[0] if files else None


def _live_leak_hints(final_version: str) -> Dict[str, Any]:
    art = _latest_artifact(LIVE_ART_DIR)
    if art is None:
        return {"note": "no live artifact yet"}
    blob = _safe_load(art)
    if not blob:
        return {"note": f"artifact {art.name} unreadable"}
    # Scan decisions for the cheap leaks improve.py knows about.
    hints = {"bad_folds": 0, "missed_value": 0, "spewy_raises": 0,
             "hands_seen": blob.get("hands_seen", 0),
             "finish": blob.get("finish"), "sample": []}
    for d in blob.get("decisions", []):
        eq = d.get("eq") or 0
        pot_odds = d.get("pot_odds") or 0
        chosen = (d.get("chosen") or {}).get("action")
        if chosen == "fold" and eq >= pot_odds + 0.08:
            hints["bad_folds"] += 1
            if len(hints["sample"]) < 3:
                hints["sample"].append(d)
        elif chosen == "check" and eq >= 0.60:
            hints["missed_value"] += 1
        elif chosen == "raise" and eq < 0.30:
            hints["spewy_raises"] += 1
    # Opponent stats go in too — they are often the best signal
    hints["opponents"] = {
        u: {k: v for k, v in s.items() if k in ("hands", "vpip", "pfr", "aggression")}
        for u, s in (blob.get("opponent_stats") or {}).items()
    }
    return hints


def _validate_agent_builds(cfg_path: Path) -> Optional[str]:
    """Try to build an agent. Return error string on failure, else None."""
    try:
        build_from_config_path(cfg_path)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def _run_one_validation_match(
    candidate: Path, incumbent: Path, tournament_timeout: float = 180.0,
    ws_port: int = 9100, spec_port: int = 8865,
) -> Dict[str, Any]:
    va = json.loads(candidate.read_text())["version"]
    vi = json.loads(incumbent.read_text())["version"]
    bots = [
        {"team": "CAND"[:32], "agent": "ensemble",
         "config": str(candidate), "version": va},
        {"team": "INCU"[:32], "agent": "ensemble",
         "config": str(incumbent), "version": vi},
    ]
    result = run_match(
        bots=bots,
        ws_port=ws_port, spectator_port=spec_port,
        invite=f"VAL-{int(time.time() * 1000) % 100000}",
        starting_stack=1000,
        tournament_timeout=tournament_timeout,
        artifacts_root=REPO_ROOT / "artifacts" / "validation",
    )
    winner_user = (result.get("winner") or "").lower()
    candidate_won = (winner_user == "cand")
    return {
        "candidate_version": va,
        "incumbent_version": vi,
        "winner": winner_user,
        "candidate_won": candidate_won,
        "error": result.get("error"),
    }


def _promote(candidate: Path) -> None:
    if FINAL.exists():
        shutil.copy(FINAL, FINAL_PREV)
    shutil.copy(candidate, FINAL)
    log.info("promoted %s -> FINAL.json (prev backed up to FINAL.prev.json)",
             candidate.name)


def _iteration(tick: int, provider: str) -> Dict[str, Any]:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    final = _safe_load(FINAL)
    if not final:
        return {"tick": tick, "skipped": "no FINAL.json"}
    incumbent_version = final.get("version", "unknown")
    leak = _live_leak_hints(incumbent_version)
    parents = [{
        "version": incumbent_version,
        "elo": None, "wins": None, "losses": None,
        "config": final,
    }]

    children = propose_mutations(
        parents, n_children=1, generation=tick,
        leak_notes={incumbent_version: leak},
        provider_name=provider,
    )
    if not children:
        return {"tick": tick, "skipped": "no child produced"}
    ch = children[0]
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", ch.get("version", f"live-{tick}"))
    cand_path = CANDIDATE_DIR / f"live-{tick:03d}-{tag}.json"
    cand_path.write_text(json.dumps(ch, indent=2))
    log.info("[tick %d] proposed candidate %s", tick, cand_path.name)

    err = _validate_agent_builds(cand_path)
    if err:
        log.warning("[tick %d] candidate build failed: %s", tick, err)
        return {"tick": tick, "candidate": str(cand_path), "rejected": f"build: {err}"}

    try:
        val = _run_one_validation_match(cand_path, FINAL)
    except Exception as e:
        log.exception("[tick %d] validation match crashed: %s", tick, e)
        return {"tick": tick, "candidate": str(cand_path), "rejected": f"match_exc: {e}"}

    if val.get("candidate_won"):
        _promote(cand_path)
        return {"tick": tick, "candidate": str(cand_path), "promoted": True,
                "validation": val, "leak": leak}
    return {"tick": tick, "candidate": str(cand_path), "promoted": False,
            "validation": val, "leak": leak}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=int, default=300,
                   help="seconds between mutation attempts")
    p.add_argument("--provider", default="claude-cli",
                   choices=["claude-cli", "claude", "deepseek"])
    p.add_argument("--ticks", type=int, default=0,
                   help="stop after N ticks (0 = forever)")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    log.info("watcher started: interval=%ds provider=%s", args.interval, args.provider)
    tick = 0
    journal = REPO_ROOT / "artifacts" / "watcher.log.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)

    try:
        while True:
            tick += 1
            t0 = time.time()
            try:
                entry = _iteration(tick, args.provider)
            except Exception as e:
                log.exception("tick %d raised: %s", tick, e)
                entry = {"tick": tick, "error": str(e)}
            entry["timestamp"] = datetime.now(timezone.utc).isoformat()
            entry["duration_sec"] = round(time.time() - t0, 1)
            with journal.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            log.info("[tick %d] %s", tick,
                     "promoted" if entry.get("promoted") else
                     entry.get("skipped") or entry.get("rejected") or "kept incumbent")

            if args.ticks and tick >= args.ticks:
                break
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        log.info("watcher stopping (ctrl-c)")


if __name__ == "__main__":
    main()

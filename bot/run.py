"""WebSocket poker bot client.

Connects to the poker-moker dealer, registers with an invite code,
runs a chosen Agent for each turn. On `tournament_over`, writes an
artifact JSON with the full decision log, then exits.

Usage:
    python3.11 -m bot.run \
        --url ws://localhost:9000 --team MyBot --invite POKER-XXX \
        --agent llm --provider deepseek \
        --artifacts-dir ./artifacts

Artifact schema (one file per match, written at `tournament_over`):
    {
      "team": "MyBot",
      "agent": "llm(deepseek:deepseek-chat)",
      "provider": "deepseek:deepseek-chat",
      "invite": "POKER-XXX",
      "started_at": "...", "ended_at": "...",
      "finish": "winner"|"eliminated"|"disconnect",
      "place": int|null,
      "opponent_stats": {username: {hands, vpip, pfr, afq, ...}},
      "decisions": [ {round, street, eq, pot_odds, chosen, ...}, ... ],
      "events": [ raw_event, ... ]   # only key events, not every message
    }
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import websockets

# Support both `python -m bot.run` and `python bot/run.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bot.agents import (
        Agent, HeuristicAgent, LLMAgent, MatchMemory, safe_fallback_action,
        build_from_config_path,
    )
    from llm.provider import make_provider
else:
    from .agents import (
        Agent, HeuristicAgent, LLMAgent, MatchMemory, safe_fallback_action,
        build_from_config_path,
    )
    from llm.provider import make_provider

log = logging.getLogger("bot")


def build_agent(
    name: str,
    provider_name: Optional[str],
    model: Optional[str],
    config_path: Optional[str] = None,
) -> Agent:
    if config_path:
        return build_from_config_path(Path(config_path))
    name = name.lower()
    if name == "heuristic":
        return HeuristicAgent()
    if name == "llm":
        provider = make_provider(provider_name, model)
        return LLMAgent(provider=provider)
    raise ValueError(f"unknown agent: {name}")


class BotRunner:
    def __init__(
        self,
        url: str,
        team: str,
        invite: str,
        agent: Agent,
        artifacts_dir: Path,
        version: str = "dev",
        config_path: Optional[str] = None,
    ) -> None:
        self.url = url
        self.team = team
        self.invite = invite
        self.agent = agent
        self.artifacts_dir = artifacts_dir
        self.version = version
        self.config_path = Path(config_path) if config_path else None
        self._config_mtime = self._stat_config_mtime()
        self.memory = MatchMemory(my_username=team.lower())
        self.events_log: list[Dict[str, Any]] = []
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.ended_at: str = ""
        self.finish: str = "unknown"
        self.place: Optional[int] = None
        self.winner: Optional[str] = None
        self._current_street = "preflop"
        self.reload_log: list[Dict[str, Any]] = []

    def _stat_config_mtime(self) -> Optional[float]:
        if self.config_path and self.config_path.exists():
            try:
                return self.config_path.stat().st_mtime
            except OSError:
                return None
        return None

    def _maybe_reload_agent(self) -> None:
        """Check the config file; if it changed, swap the agent in-process.

        Called between hands. Never raises: on any error the current agent
        is kept and we log the reason.
        """
        if not self.config_path:
            return
        current_mtime = self._stat_config_mtime()
        if current_mtime is None or current_mtime == self._config_mtime:
            return
        try:
            import json as _json
            new_cfg = _json.loads(self.config_path.read_text())
            new_agent = build_from_config_path(self.config_path)
        except Exception as e:
            log.warning("hot-reload: failed to load %s: %s — keeping %s",
                        self.config_path, e, self.version)
            # Advance mtime so we don't retry the same broken file every hand
            self._config_mtime = current_mtime
            self.reload_log.append({
                "at": datetime.now(timezone.utc).isoformat(),
                "ok": False, "error": str(e), "hands_seen": self.memory.hands_seen,
            })
            return
        old_version = self.version
        new_version = new_cfg.get("version", "ensemble-dev")
        self.agent = new_agent
        self.version = new_version
        self._config_mtime = current_mtime
        log.info("hot-reload: %s -> %s (after %d hands)",
                 old_version, new_version, self.memory.hands_seen)
        self.reload_log.append({
            "at": datetime.now(timezone.utc).isoformat(),
            "ok": True, "from": old_version, "to": new_version,
            "hands_seen": self.memory.hands_seen,
        })

    async def run(self) -> None:
        log.info("Connecting to %s as %s", self.url, self.team)
        try:
            async with websockets.connect(self.url, ping_interval=30) as ws:
                await ws.send(json.dumps({
                    "type": "register", "team": self.team, "invite": self.invite,
                }))
                reg = json.loads(await ws.recv())
                if reg.get("type") != "registered":
                    log.error("registration failed: %s", reg)
                    self.finish = "register_failed"
                    return
                self.memory.my_username = reg.get("username", self.team.lower())
                log.info("registered as %s", self.memory.my_username)

                async for raw in ws:
                    msg = json.loads(raw)
                    t = msg.get("type")
                    if t == "turn":
                        await self._handle_turn(ws, msg)
                    elif t == "cards":
                        # Start-of-round marker from dealer
                        round_num = msg.get("round", 0)
                        participants = {p.get("username") for p in (msg.get("players") or [])}
                        if not participants:
                            # Fallback: track opponent set lazily in events
                            participants = {self.memory.my_username}
                        self.agent.on_hand_start(self.memory, round_num, participants)
                        self._current_street = "preflop"
                    elif t == "event":
                        # Track street context
                        if msg.get("street"):
                            self._current_street = msg["street"]
                        msg_ctx = dict(msg)
                        msg_ctx["street_context"] = self._current_street
                        self.agent.on_event(self.memory, msg_ctx)
                        self.events_log.append(msg)
                    elif t == "round_end":
                        self.agent.on_hand_end(self.memory)
                        self.events_log.append(msg)
                        # Safe point between hands: flush live snapshot + reload.
                        self._flush_live_artifact()
                        self._maybe_reload_agent()
                    elif t == "showdown":
                        self.events_log.append(msg)
                    elif t == "eliminated":
                        self.finish = "eliminated"
                        self.place = msg.get("place")
                        log.info("eliminated at place %s", self.place)
                    elif t == "tournament_over":
                        self.finish = "winner" if msg.get("winner") == self.memory.my_username else "finished"
                        self.winner = msg.get("winner")
                        log.info("tournament over, winner=%s", self.winner)
                        break
                    elif t == "error":
                        log.warning("server error: %s", msg.get("text"))

        except (websockets.ConnectionClosed, ConnectionError) as e:
            log.warning("connection closed: %s", e)
            if self.finish == "unknown":
                self.finish = "disconnect"
        finally:
            self.ended_at = datetime.now(timezone.utc).isoformat()
            self._write_artifact()

    async def _handle_turn(self, ws, turn: Dict[str, Any]) -> None:
        # Record street context from the turn itself
        if turn.get("street"):
            self._current_street = turn["street"]

        try:
            action = self.agent.decide(turn, self.memory)
        except Exception as e:
            log.exception("agent.decide raised: %s", e)
            action = safe_fallback_action(turn)

        reply = {
            "type": "action",
            "turn_id": turn["turn_id"],
            "action": action["action"],
            "amount": int(action.get("amount", 0)),
        }
        await ws.send(json.dumps(reply))

    def _build_artifact_payload(self) -> Dict[str, Any]:
        opp_stats = {
            u: {
                "hands": s.hands, "vpip": s.vpip, "pfr": s.pfr,
                "aggression": s.aggression, "fold_to_bet": s.fold_to_bet,
                "bets_raises": s.bets_raises, "calls": s.calls,
                "folds_to_bet": s.folds_to_bet, "bets_faced": s.bets_faced,
            }
            for u, s in self.memory.opponent_model.all_stats().items()
        }
        return {
            "team": self.team,
            "username": self.memory.my_username,
            "agent": self.agent.name,
            "version": self.version,
            "url": self.url,
            "invite": self.invite,
            "started_at": self.started_at,
            "ended_at": self.ended_at or datetime.now(timezone.utc).isoformat(),
            "finish": self.finish,
            "place": self.place,
            "winner": self.winner,
            "hands_seen": self.memory.hands_seen,
            "opponent_stats": opp_stats,
            "decisions": self.memory.decisions,
            "events": self.events_log[-500:],
            "reload_log": self.reload_log,
        }

    def _flush_live_artifact(self) -> None:
        """Write a rolling snapshot to artifacts/final/live.json between hands.

        Atomic: writes to tmp then renames. Never raises.
        """
        try:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            payload = self._build_artifact_payload()
            payload["live"] = True
            target = self.artifacts_dir / "live.json"
            tmp = self.artifacts_dir / "live.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2, default=str))
            tmp.replace(target)
        except Exception as e:
            log.warning("live flush failed: %s", e)

    def _write_artifact(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{self.started_at.replace(':', '-')}_{self.team}.json"
        path = self.artifacts_dir / fname
        opp_stats = {
            u: {
                "hands": s.hands, "vpip": s.vpip, "pfr": s.pfr,
                "aggression": s.aggression, "fold_to_bet": s.fold_to_bet,
                "bets_raises": s.bets_raises, "calls": s.calls,
                "folds_to_bet": s.folds_to_bet, "bets_faced": s.bets_faced,
            }
            for u, s in self.memory.opponent_model.all_stats().items()
        }
        payload = {
            "team": self.team,
            "username": self.memory.my_username,
            "agent": self.agent.name,
            "version": self.version,
            "url": self.url,
            "invite": self.invite,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "finish": self.finish,
            "place": self.place,
            "winner": self.winner,
            "hands_seen": self.memory.hands_seen,
            "opponent_stats": opp_stats,
            "decisions": self.memory.decisions,
            "events": self.events_log[-500:],  # cap size
            "reload_log": self.reload_log,
        }
        path.write_text(json.dumps(payload, indent=2, default=str))
        log.info("artifact written: %s", path)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    try:
        return int(v) if v else default
    except ValueError:
        return default


def main() -> None:
    p = argparse.ArgumentParser(description="Poker bot (WebSocket)")
    p.add_argument("--url", default=os.environ.get("WS_URL", "ws://localhost:9000"))
    p.add_argument("--team", default=os.environ.get("TEAM_NAME", "HeuBot"))
    p.add_argument("--invite", default=os.environ.get("INVITE_CODE", "POKER-LOCAL"))
    p.add_argument("--agent", default=os.environ.get("AGENT", "heuristic"),
                   choices=["heuristic", "llm", "ensemble"])
    p.add_argument("--provider", default=os.environ.get("LLM_PROVIDER"),
                   choices=[None, "claude-cli", "claude", "deepseek"], nargs="?")
    p.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    p.add_argument("--config", default=os.environ.get("AGENT_CONFIG"),
                   help="Path to registry/vNNN.json. Overrides --agent.")
    p.add_argument("--artifacts-dir", default=os.environ.get(
        "ARTIFACTS_DIR",
        str(Path(__file__).resolve().parent.parent / "artifacts")))
    p.add_argument("--version", default=os.environ.get("AGENT_VERSION", "dev"))
    p.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    agent = build_agent(args.agent, args.provider, args.model, args.config)
    version = args.version
    if args.config:
        try:
            import json as _json
            cfg_ver = _json.loads(Path(args.config).read_text()).get("version")
            if cfg_ver:
                version = cfg_ver
        except Exception:
            pass
    log.info("agent=%s team=%s url=%s version=%s", agent.name, args.team, args.url, version)

    runner = BotRunner(
        url=args.url, team=args.team, invite=args.invite, agent=agent,
        artifacts_dir=Path(args.artifacts_dir), version=version,
        config_path=args.config,
    )
    asyncio.run(runner.run())


if __name__ == "__main__":
    main()

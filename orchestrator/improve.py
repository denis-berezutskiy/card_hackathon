"""Claude-driven mutation of registry configs.

Reads scoreboard + recent match artifacts, asks Claude to propose N new
candidate configs (mutations of the top performers), writes them to
registry/vNNN-<tag>.json and returns their paths.

Usage:
    python3.11 -m orchestrator.improve --parents 2 --children 3 --generation 1
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from llm.provider import ClaudeProvider, DeepSeekProvider, make_provider

log = logging.getLogger("improve")

REGISTRY = REPO_ROOT / "registry"
SCOREBOARD = REGISTRY / "scoreboard.json"
ARTIFACTS = REPO_ROOT / "artifacts"


META_SYSTEM = """You are a poker strategy researcher evolving a No-Limit Hold'em bot.
Given parent configurations and their results, propose a NEW mutated configuration
likely to beat the incumbent.

Respond with ONLY a JSON array (no prose, no markdown fences). Each element is a
complete config. Keep the schema IDENTICAL to the parent.

STRICT SCHEMA — do not invent fields:

Top-level keys: version, parent, generation, notes, sub_agents, gate
  - version: unique string, pattern "vNNN-<short-tag>"
  - parent: version string of the parent config
  - generation: integer
  - notes: free text, one short sentence

sub_agents: a dict of {name: spec}. Each spec is ONE OF:

  Heuristic spec:
    {"type": "heuristic", "params": {
        "equity_iters": int (50-500),
        "fold_thresh":  float (0.10-0.50),
        "call_thresh":  float (0.20-0.70),
        "raise_thresh": float (0.40-0.85),
        "shove_thresh": float (0.60-0.95)
    }}
    DO NOT ADD other params. No margin, no aggression, no pot_odds fields.

  LLM spec:
    {"type": "llm",
     "provider": "deepseek" | "claude-cli",
     "model": str,
     "timeout": float (seconds),
     "equity_iters": int,
     "system_prompt": str}

gate: {"rules": [...], "default": "<sub_agent_name>"}

  Each rule: {"when": "<python expression string>", "use": "<sub_agent_name>"}
  The `when` field MUST BE A STRING — never an object/dict.
  The expression is eval'd against these variables ONLY:
    street       (str, one of 'preflop','flop','turn','river')
    board_len    (int, 0..5)
    pot          (int)
    to_call      (int)
    stack        (int)
    eq_guess     (float, 0.0-1.0, a preflop-strength estimate only)
    opps         (int, number of active opponents)
    committed_frac (float, to_call/(stack+to_call))
    round        (int, hand number)
    hands_seen   (int)

  Example valid rules:
    {"when": "street == 'preflop' and to_call == 0", "use": "tight"}
    {"when": "committed_frac >= 0.3", "use": "lag"}

  Rules are evaluated in order; first match wins; default applies if none match.

Focus mutations on: heuristic threshold tweaks, gate-rule changes, LLM prompt wording.
Stay pragmatic: small targeted edits beat radical rewrites.
"""


def collect_leak_hints(match_art_dir: Path, my_version: str) -> Dict[str, Any]:
    """Scan bot artifacts from a recent match for obvious leaks.

    Very cheap heuristics:
      - equity >= 0.55 but folded when can_check: missed value
      - pot_odds + 0.05 < eq but folded: bad fold
      - eq < 0.25 but raised: spewy
    """
    hints = {"bad_folds": 0, "missed_value": 0, "spewy_raises": 0, "sample": []}
    for p in match_art_dir.glob("bot_*.json"):
        try:
            blob = json.loads(p.read_text())
        except Exception:
            continue
        if blob.get("version") != my_version:
            continue
        for d in blob.get("decisions", []):
            eq = d.get("eq", 0) or 0
            pot_odds = d.get("pot_odds", 0) or 0
            chosen = (d.get("chosen") or {}).get("action")
            if chosen == "fold" and eq >= pot_odds + 0.08:
                hints["bad_folds"] += 1
                if len(hints["sample"]) < 5:
                    hints["sample"].append({"kind": "bad_fold", **d})
            elif chosen == "check" and eq >= 0.60:
                hints["missed_value"] += 1
            elif chosen == "raise" and eq < 0.30:
                hints["spewy_raises"] += 1
    return hints


def propose_mutations(parents: List[Dict[str, Any]], n_children: int, generation: int,
                      leak_notes: Dict[str, Dict[str, Any]],
                      provider_name: str = "claude-cli") -> List[Dict[str, Any]]:
    provider = make_provider(provider_name, None)

    user_msg = {
        "instruction": f"Propose {n_children} new bot configs for generation {generation}. "
                       f"They should be mutations of the top-performing parent(s). "
                       f"Target known leaks when possible.",
        "parents": parents,
        "leak_report": leak_notes,
        "schema_note": "Each config has keys: version, parent (version id), generation, "
                       "notes, sub_agents (dict of name->spec), gate (dict with rules list + default).",
        "output_format": "A JSON array of configs only, no prose.",
    }

    raw = provider.complete(
        system=META_SYSTEM,
        user=json.dumps(user_msg, indent=2),
        max_tokens=4000,
        timeout=180.0,
    )
    log.info("Claude meta response (%d chars): %s...", len(raw), raw[:200].replace("\n", " "))

    # Strip possible ```json fences
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        arr = json.loads(text)
    except json.JSONDecodeError:
        # Try to locate a JSON array
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            log.error("could not parse Claude output: %r", raw)
            return []
        arr = json.loads(m.group(0))

    if not isinstance(arr, list):
        log.error("expected array, got %s", type(arr))
        return []
    return arr


def write_child_configs(children: List[Dict[str, Any]]) -> List[Path]:
    out: List[Path] = []
    for ch in children:
        v = ch.get("version") or f"unnamed-{id(ch)}"
        # sanitize filename
        fname = re.sub(r"[^A-Za-z0-9_.-]", "_", v) + ".json"
        path = REGISTRY / fname
        if path.exists():
            # avoid overwriting
            path = REGISTRY / re.sub(r"\.json$", "_alt.json", fname)
        path.write_text(json.dumps(ch, indent=2))
        out.append(path)
        log.info("wrote mutation %s", path)
    return out


def latest_league_dir() -> Path | None:
    dirs = sorted(ARTIFACTS.glob("league_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs[0] if dirs else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parents", type=int, default=2, help="top-K parents to mutate")
    p.add_argument("--children", type=int, default=3, help="how many mutations to produce")
    p.add_argument("--generation", type=int, required=True)
    p.add_argument("--provider", default="claude-cli",
                   choices=["deepseek", "claude", "claude-cli"])
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    sb = json.loads(SCOREBOARD.read_text())
    played = [v for v in sb["versions"].values() if v.get("matches", 0) > 0]
    if not played:
        log.error("no versions with matches in scoreboard yet")
        sys.exit(1)

    top = sorted(played, key=lambda x: x["elo"], reverse=True)[:args.parents]
    parent_configs: List[Dict[str, Any]] = []
    leak_notes: Dict[str, Dict[str, Any]] = {}
    latest = latest_league_dir()
    for entry in top:
        cfg_path = Path(entry["config"])
        parent_configs.append({
            "version": entry["version"],
            "elo": round(entry["elo"], 1),
            "wins": entry["wins"], "losses": entry["losses"],
            "config": json.loads(cfg_path.read_text()),
        })
        if latest:
            for md in latest.iterdir():
                if md.is_dir():
                    h = collect_leak_hints(md, entry["version"])
                    if any(h[k] > 0 for k in ("bad_folds", "missed_value", "spewy_raises")):
                        leak_notes.setdefault(entry["version"], {"bad_folds": 0,
                                                                 "missed_value": 0,
                                                                 "spewy_raises": 0,
                                                                 "sample": []})
                        for k in ("bad_folds", "missed_value", "spewy_raises"):
                            leak_notes[entry["version"]][k] += h[k]
                        leak_notes[entry["version"]]["sample"].extend(h["sample"][:2])

    log.info("mutating from top %d parents: %s",
             len(parent_configs), [p["version"] for p in parent_configs])

    children = propose_mutations(parent_configs, args.children, args.generation, leak_notes,
                                 provider_name=args.provider)
    paths = write_child_configs(children)
    print(json.dumps({"new_configs": [str(p) for p in paths]}, indent=2))


if __name__ == "__main__":
    main()

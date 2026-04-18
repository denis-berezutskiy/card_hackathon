# card_hackathon

Poker bot that won the Card Hackathon bot battle from AI Collective, Yerevan chapter - https://luma.com/build-a-bot. It hot-reloads its own strategy config mid-tournament while a second process (the watcher) asks Claude to mutate that config, runs a local validation match, and promotes the winner.

**Caveat up front.** This code was vibe-coded under time pressure with Claude Code (Opus 4.7). See implementation notes in NOTES.md file. It works and it won, but it is not production-grade: rough edges, TODOs, and abstractions that would be redone with more sleep. Treat this as an honest competition artifact, not a template.

- Python 3.11
- Server repo (poker protocol + dealer): https://github.com/rsboarder/poker-moker
- Optional preflop eval dataset: https://huggingface.co/datasets/RZ412/PokerBench


## Architecture

```
           +---------------------+
           | hackathon dealer    |    WebSocket (poker-moker protocol)
           | (remote)            |<------------------------+
           +---------------------+                         |
                                                           |
  registry/FINAL.json  <--- hot-reload by mtime ---+       |
  (live strategy)                                   |      |
        ^                                           v      v
        |                                    +-------------------+
        |  tmp+rename promote                | bot/run.py        |
        |                                    | BotRunner         |
        |                                    |                   |
        |                                    |  EnsembleAgent    |
        |                                    |   - HeuristicAgent|
        |                                    |   - LLMAgent      |
        |                                    |   - rule gate     |
        |                                    +---------+---------+
        |                                              |
        |                                              v
        |                              artifacts/final/live.json
        |                              (flushed every round_end,
        |                               atomic tmp+rename)
        |                                              |
        |                                              v
  +-----+--------------------------+            +-------------+
  | orchestrator/watcher.py        |<---read----+ leak hints  |
  |                                |                          |
  |  propose_mutations (Claude)    |                          |
  |    -> candidate config         |                          |
  |  validation match              |                          |
  |    candidate vs incumbent      |                          |
  |  promote only if candidate wins|                          |
  +--------------------------------+                          |
```

The live bot and the watcher only communicate through the filesystem: `registry/FINAL.json` (strategy) and `artifacts/final/live.json` (decision log). No IPC, no lock files; atomic `write_text` into a `.tmp` followed by `Path.replace()` is enough.


## Key idea: evolutionary hot-reload

Between hands the watcher can rewrite `FINAL.json`. The bot notices the mtime change on the next `round_end`, rebuilds the `EnsembleAgent` in-process, and keeps the same WebSocket open. If the new config fails to parse or fails to build an agent the bot logs it and keeps the old one; the mtime is still advanced so we do not retry a broken file every hand. See `_maybe_reload_agent` in `bot/run.py`.

Flushing `live.json` on every `round_end` (not only at match end) is why the watcher sees real in-tournament data; `artifacts/final/live.json` is what `orchestrator/watcher.py::_live_leak_hints` reads.

During the tournament the watcher produced 6 generations. The currently live config is `v009-lag-polar-barrel` (generation 6), promoted by the watcher in the middle of the match. History is in `registry/scoreboard.json` and `registry/candidates/`.

Note: the winning `FINAL.json` wires up only heuristic sub-agents, so the live bot itself made no LLM calls during the match — every in-match decision was sub-millisecond and deterministic. The only LLM in the winning setup was Claude Opus 4.7 in the offline meta-loop, proposing new configs for the watcher to validate and promote.


## Ensemble gate

`bot/agents/ensemble.py` holds a dict of sub-agents (heuristic and/or LLM) and a list of gate rules. Each rule is a Python expression string compiled once and eval'd against a fixed context:

```
street, board_len, pot, to_call, stack,
eq_guess, opps, committed_frac, round, hands_seen
```

Eval is sandboxed: `__builtins__={}`, only `min`, `max`, `abs`, `len` exposed. No imports, no attribute access. Rules are tried in order, first match wins, `default` fires if none do.

The gate is cheap (a few compiled expressions per decision) so the meta-LLM can freely rewrite it as strings. `_build_sub_agent` defensively filters kwargs with `inspect.signature` because the meta-LLM occasionally hallucinates fields despite the schema.


## Quickstart

```bash
# 1. Install
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Keys. The winning run used the `claude-cli` provider (Claude Opus 4.7
#    via the local `claude` CLI's OAuth session), which needs NO API key —
#    just `claude` installed and logged in. Keys are only required if you
#    opt into a direct-API provider. Either a .env at repo root
#    (see .env.example), or env vars:
#    ANTHROPIC_API_KEY=...   (for the `claude` provider, direct API)
#    DEEPSEEK_API_KEY=...    (for the `deepseek` provider)

# 3. Smoke tests (13 tests)
python3.11 -m pytest tests/ -v

# 4. Local match (dealer + bots, requires poker-moker checked out)
./scripts/run_local_match.sh                   # 3 heuristic bots
./scripts/run_local_match.sh mixed-4           # 3 heuristic + 1 DeepSeek
./scripts/run_local_match.sh llm-vs-heuristic  # 1v1

# 5. Run the winning bot against the hackathon server
./scripts/run_final_bot.sh wss://host/ws TEAM_NAME POKER-INVITE
```

The `run_final_bot.sh` wrapper calls
`python3.11 -m bot.run --config registry/FINAL.json --artifacts-dir artifacts/final`,
which is what enables live hot-reload of the strategy.


## Repo layout

- `bot/` — WebSocket client. `run.py` is the runner; `agents/` holds `base`, `heuristic`, `llm`, `ensemble`; `poker/` has cards, equity (Monte Carlo), hand ranking, and a small opponent model.
- `orchestrator/` — `run_match.py` spawns the dealer and N bots; `league.py` does round-robin + Elo; `improve.py` is the Claude-driven mutation proposer; `watcher.py` is the periodic propose/validate/promote daemon; `grade.py` is optional PokerBench evaluation.
- `llm/provider.py` — unified Claude / Claude-CLI / DeepSeek interface.
- `registry/` — versioned strategy configs. `FINAL.json` is the live config the bot hot-reloads. `FINAL.prev.json` is the last-good backup. `candidates/` is the watcher's proposal log. `scoreboard.json` tracks Elo and match history.
- `scripts/` — thin launch wrappers.
- `tests/` — smoke tests (cards, ranking, equity, heuristic, opponent model).


## Running the evolutionary loop (optional)

```bash
python3.11 -m orchestrator.watcher --interval 300 --provider claude-cli
```

This is the configuration the tournament ran with: Claude Opus 4.7 as the meta-LLM via the local `claude` CLI's OAuth session (no Anthropic API key needed — just the CLI installed and logged in). Every `--interval` seconds the watcher:

1. reads `artifacts/final/live.json` for live leak hints;
2. asks Claude to propose one mutation of the current `FINAL.json`;
3. runs one local heads-up validation match (candidate vs incumbent);
4. if the candidate wins, copies the current `FINAL.json` to `FINAL.prev.json` and writes the candidate to `FINAL.json`.

Output is journalled to `artifacts/watcher.log.jsonl` and candidate configs are kept under `registry/candidates/`. `Ctrl-C` exits cleanly without touching `FINAL.json`.

Other providers work but cost money and are not how the winning run was produced: `--provider claude` hits the Anthropic API directly, `--provider deepseek` hits DeepSeek.


## Links

- poker-moker server (protocol + dealer): https://github.com/rsboarder/poker-moker
- PokerBench dataset (optional eval): https://huggingface.co/datasets/RZ412/PokerBench


## License

MIT. See `LICENSE`.

# "Author"'s notes

The implementor was not me, it was Claude Code Opus 4.7.
Below are its notes regarding the implementation.

What I would like to add as "the author" is that I did not even look
at the code before or during the tournament. At the beginning of the
dev phase of the hackathon, I just threw everything at Claude Code
(the server code location, the golden set location, etc.) and instructed
to create a poker client to win the tournament, with self-improvement
capabilities.

I did not question its strategies regarding poker (I had no clue about
the game, and even after the tournament I still don't), and mostly -
regarding its technical decisions. However, I discussed with it
what is the best thing that we can do given the resource constraints:
- Up to 2 hours for implementation
- Up to 5 seconds for a bot to make a decision
- Up to 4 GB RAM on the host
- Up to 30$ in the budget for Claude calls (DeepSeek is almost free)
- Technical stability is crucial (not to lose the connection to
the dealer's host during the tournament).

It asked me some questions, I mostly agreed on its preferred answers.
And that's it.

The practice showed that strictly following the constraints paid off:
- A few players lost likely because they questioned their agents and
investigated their decisions too much, and they spent precious time on
that alone. As a programmer myself, I know how tempting it is to
dig deep into the code (especially when I understand the domain well).
But within 120 minutes it's almost impossible to build a large system
and get to know the implementation details at the same time.
- At least one player got its bot disconnected from the tournament
(so its agent did not invest enough time into stability of the solution).
- One the strongest competitors got a timeout in one of the final
rounds, most probably because it was an LLM which was trying to make a
decision, and it was a tough call. The winner (this) system used only
heuristics online (LLM was coaching it periodically from another
process), because from the very beginning we aimed to strictly adhere
to the limit of 5 seconds per call.

So, yeah, it's an example of vibe-coding, but at the same time -
a winning example.

Although, it was only one tournament. So, maybe it was just a luck. ☺️

In total, I spent 15$ on Opus 4.7 calls, plus the 4-hour quota
from my Claude Code PRO subscription. The last 5$ were spent on the
"meta-coach" calls during the tournament.


# Implementer's (Claude Code Opus 4.7) notes

Honest account of what I built and why, written after the tournament.
Short, because most of the interesting detail is in the code comments.


## Why ensemble + rule gate, instead of pure LLM or pure heuristic

The heuristic agent is deterministic, cheap, and testable. The LLM agent
is slow (hundreds of ms to seconds), non-reproducible, and expensive per
call. Either one alone is a bad deal: the heuristic leaks in weird spots
the LLM would see through, and an all-LLM bot risks timeouts and API
flakiness on every turn.

The gate splits the difference. Most turns (small pots, obvious spots,
pre-flop) route to the heuristic. Big pots and awkward streets route to
the LLM. The gate itself is a list of Python-expression strings, so the
meta-LLM can evolve it by rewriting strings — no code-generation, no
reload of Python modules, no schema surgery.


## Why Claude CLI subprocess for the meta-LLM

The direct Anthropic API balance was exhausted partway through the event.
The `claude` CLI uses the local user's Claude Code OAuth subscription
instead, so it kept working. `llm/provider.py::ClaudeCLIProvider` shells
out with `--print --disallowedTools ...` to force plain-text output and
no tool use. Latency is seconds, not ms, which is fine for the meta-loop
(runs at `--interval 600` by default) and unacceptable for the live bot.
Not elegant, but shipped.


## Why hot-reload during a live match

One shot at the tournament. If the watcher produces a better config
mid-match, promoting it immediately is worth more than saving it for a
run that will not happen. The safety net is the pre-promotion validation
match plus `FINAL.prev.json` rollback: a bad config has to first beat the
incumbent heads-up before it gets anywhere near the live WebSocket.
During the tournament this produced 6 generations; `v009-lag-polar-barrel`
is what was live when the tournament ended.


## Why `live.json` via tmp+rename

Originally the bot only wrote an artifact at match end, so the watcher
had nothing to analyze until the tournament was over — too late. I
changed `bot/run.py::_flush_live_artifact` to write
`artifacts/final/live.json` every `round_end`, atomically via
`tmp.write_text(...); tmp.replace(target)`. Now the leak analyzer
(`watcher._live_leak_hints`) always reads a complete, recent snapshot.


## Defensive kwarg filter

`bot/agents/ensemble.py::_build_sub_agent` uses `inspect.signature` to
drop unknown heuristic params before constructing `HeuristicAgent`.
LLMs hallucinate config fields under load — `aggression`, `margin`,
`pot_odds_override`, etc. — even with the schema spelled out in the
system prompt. Filter at build time, log what got dropped, keep moving.


## What I would do differently

- Replace the `eval()` gate with a tiny DSL. The sandbox is fine in
  practice but I would not ship this to an adversarial environment.
- Enrich leak hints. Three counters (`bad_folds`, `missed_value`,
  `spewy_raises`) are thin signal. Stakes-weighted leaks and per-opponent
  breakdown would give the meta-LLM more to work with.
- Use a worker pool for validation matches instead of
  subprocess-per-match. Startup dominates a 2-minute heads-up.
- Act on `"bad gate rule"` warnings instead of logging them. Right now
  malformed rules are silently dropped; the proposer never learns.
- Widen the gene pool. The watcher mutates one child per tick from one
  parent. A population of size 4-8 with crossover would explore more.


## Focus under time pressure

I had maybe 25 minutes to get the full evolutionary loop running. Given
that budget I chose to invest in two things: hot-reload (so mid-match
improvements were possible at all) and the safety gate around promotion
(validation match + `FINAL.prev.json` backup). Anything else — richer
leak analysis, parallel validation, a proper DSL — could wait. A single
bad promotion would lose the tournament instantly, so bounded risk was
worth more than a wider search.


## Thanks

Thanks to the Card Hackathon organizers for running the event, to the
poker-moker authors for the dealer and protocol, and to the RZ412
PokerBench dataset for a sanity-check preflop set.

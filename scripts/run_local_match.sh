#!/usr/bin/env bash
# Run a local poker match: dealer + N bot clients.
#
# Usage:
#   ./scripts/run_local_match.sh                   # 3 heuristic bots
#   ./scripts/run_local_match.sh mixed-4           # 3 heuristic + 1 DeepSeek LLM
#   ./scripts/run_local_match.sh llm-vs-heuristic  # 1v1
#
# Artifacts land in artifacts/<match-id>/
set -euo pipefail

PRESET="${1:-heuristic-3}"
cd "$(dirname "$0")/.."

python3.11 -m orchestrator.run_match \
    --preset "$PRESET" \
    --ws-port 9000 \
    --spectator-port 8765 \
    --starting-stack 1000 \
    --tournament-timeout 600 \
    --log-level INFO

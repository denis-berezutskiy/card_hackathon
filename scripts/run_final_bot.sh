#!/usr/bin/env bash
# Launch the tournament-winning bot against the hackathon server.
#
# Usage:
#   ./scripts/run_final_bot.sh <WS_URL> <TEAM_NAME> <INVITE_CODE>
#
# Example:
#   ./scripts/run_final_bot.sh wss://server.hackathon.host/ws TEAM_DB POKER-ABC123
set -euo pipefail

WS_URL="${1:?ws url required (e.g. wss://host/ws)}"
TEAM="${2:?team name required}"
INVITE="${3:?invite code required}"

cd "$(dirname "$0")/.."

exec python3.11 -m bot.run \
    --url "$WS_URL" \
    --team "$TEAM" \
    --invite "$INVITE" \
    --config registry/FINAL.json \
    --artifacts-dir artifacts/final \
    --log-level INFO

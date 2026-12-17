#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${WORKSPACE}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${WORKSPACE}/data"

BG_MODE=false
ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--bg" ]]; then
    BG_MODE=true
  else
    ARGS+=("$arg")
  fi
done

if [[ ${#ARGS[@]} -eq 0 ]]; then
  ARGS=(daemon --poll-seconds 300)
fi

if [[ "$BG_MODE" == true ]]; then
  PID_FILE="${WORKSPACE}/data/bot.pid"
  LOG_FILE="${WORKSPACE}/data/bot_stdout.log"
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "quantbot already running with PID $(cat "$PID_FILE")"
    exit 0
  fi
  nohup "$PYTHON_BIN" -m quantbot "${ARGS[@]}" >> "$LOG_FILE" 2>&1 &
  BOT_PID=$!
  echo "$BOT_PID" > "$PID_FILE"
  echo "Started quantbot in background (PID: $BOT_PID, log: $LOG_FILE)"
else
  exec "$PYTHON_BIN" -m quantbot "${ARGS[@]}"
fi

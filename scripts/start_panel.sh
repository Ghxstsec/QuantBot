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

HOST="${QUANTBOT_HOST:-${HOST:-0.0.0.0}}"
PORT="${QUANTBOT_PORT:-${PORT:-8501}}"

BG_MODE=false
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--bg" ]]; then
    BG_MODE=true
  else
    EXTRA_ARGS+=("$arg")
  fi
done

print_urls() {
  echo "QuantBot Web Panel reachable URLs (port ${PORT}):"
  echo "  - http://127.0.0.1:${PORT}"
  if command -v ip >/dev/null 2>&1; then
    while IFS= read -r line; do
      iface=$(awk '{print $1}' <<< "$line")
      state=$(awk '{print $2}' <<< "$line")
      addr=$(awk '{print $3}' <<< "$line" | cut -d/ -f1)
      if [[ "$iface" != "lo" && "$state" != "DOWN" && -n "$addr" && "$addr" != 127.* ]]; then
        echo "  - http://${addr}:${PORT} (${iface})"
      fi
    done < <(ip -4 -brief addr show 2>/dev/null || true)
  elif command -v hostname >/dev/null 2>&1; then
    for addr in $(hostname -I 2>/dev/null || true); do
      if [[ "$addr" != 127.* && "$addr" != *:* ]]; then
        echo "  - http://${addr}:${PORT}"
      fi
    done
  fi
}

CMD=("$PYTHON_BIN" -m quantbot web --host "${HOST}" --port "${PORT}")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "$BG_MODE" == true ]]; then
  PID_FILE="${WORKSPACE}/data/panel.pid"
  LOG_FILE="${WORKSPACE}/data/web_panel.log"
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "QuantBot web panel already running with PID $(cat "$PID_FILE")"
    print_urls
    exit 0
  fi
  nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 &
  PANEL_PID=$!
  echo "$PANEL_PID" > "$PID_FILE"
  echo "Started QuantBot web panel in background (PID: $PANEL_PID, log: $LOG_FILE)"
  print_urls
else
  print_urls
  exec "${CMD[@]}"
fi

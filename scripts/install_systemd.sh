#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${PROJECT_DIR}/.venv/bin/python3" ]]; then
  PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
mkdir -p "$SYSTEMD_USER_DIR"

for svc in quant-paper-bot.service quant-web-panel.service; do
  SRC_FILE="${PROJECT_DIR}/deploy/${svc}"
  DST_FILE="${SYSTEMD_USER_DIR}/${svc}"
  sed \
    -e "s|__PROJECT_DIR__|${PROJECT_DIR}|g" \
    -e "s|__PYTHON_BIN__|${PYTHON_BIN}|g" \
    "$SRC_FILE" > "$DST_FILE"
  echo "Installed ${DST_FILE}"
done

if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload || true
  echo ""
  echo "To enable and start both services 24/7:"
  echo "  systemctl --user enable --now quant-paper-bot.service quant-web-panel.service"
  echo "  systemctl --user status quant-paper-bot.service quant-web-panel.service"
  echo ""
  echo "Optional (keep running after logout):"
  echo "  sudo loginctl enable-linger \"\$USER\""
fi

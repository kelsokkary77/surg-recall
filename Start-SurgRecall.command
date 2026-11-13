#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"

# Read PORT from .env if present (defaults to 8000)
PORT="8000"
if [ -f ".env" ]; then
  ENV_PORT="$(grep -E '^PORT=' .env | tail -n 1 | cut -d '=' -f 2- | tr -d '[:space:]')"
  if [ -n "$ENV_PORT" ]; then
    PORT="$ENV_PORT"
  fi
fi

# Wait in background until server is ready, then open default browser automatically
(
  for _ in $(seq 1 60); do
    if curl -s -o /dev/null "http://127.0.0.1:${PORT}/healthz"; then
      open "http://127.0.0.1:${PORT}"
      break
    fi
    sleep 0.5
  done
) &

./start.sh
status=$?

if [ "$status" -ne 0 ]; then
  echo ""
  echo "SurgRecall stopped with exit code $status."
  read -r -p "Press Enter to close this window..."
fi

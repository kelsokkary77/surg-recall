#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

REBUILD=false
for arg in "$@"; do
  case "$arg" in
    --rebuild)
      REBUILD=true
      ;;
    *)
      echo "Unknown option: $arg"
      echo "Usage: ./start.sh [--rebuild]"
      exit 1
      ;;
  esac
done

# 1. Locate Python 3.11+
PYTHON_BIN=""
for candidate in python3.12 python3.13 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "Error: Python 3.11+ is required." >&2
  exit 1
fi
echo "Using Python: $("$PYTHON_BIN" --version)"

# 2. Check Node 18+
if ! command -v node >/dev/null 2>&1; then
  echo "Error: Node.js 18+ is required." >&2
  exit 1
fi
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$NODE_MAJOR" -lt 18 ]; then
  echo "Error: Node.js 18+ is required (found $(node -v))." >&2
  exit 1
fi
echo "Using Node: $(node -v)"

# 3. Bootstrap .env if missing
if [ ! -f ".env" ]; then
  cp .env.example .env
  GENERATED_TOKEN="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_urlsafe(32))')"
  GENERATED_TOKEN="$GENERATED_TOKEN" "$PYTHON_BIN" -c '
import os
from pathlib import Path
p = Path(".env")
text = p.read_text()
text = text.replace("APP_TOKEN=change-me-to-a-long-random-token", "APP_TOKEN=" + os.environ["GENERATED_TOKEN"])
p.write_text(text)
'
  echo "Created .env with a generated APP_TOKEN."
  echo "NOTE: Set LLM_API_KEY in .env before uploading guidelines or running vector search."
fi

# 4. Create venv & install Python dependencies
if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
elif [ "$REBUILD" = true ]; then
  echo "Updating Python dependencies (--rebuild)..."
  .venv/bin/pip install -r requirements.txt
fi

# Verify SQLite FTS5 before starting
.venv/bin/python -c "from backend.db import verify_fts5; verify_fts5()"

# 5. Build frontend if dist missing or --rebuild passed
if [ ! -d "frontend/dist" ] || [ "$REBUILD" = true ]; then
  echo "Building frontend..."
  pushd frontend >/dev/null
  if [ ! -d "node_modules" ] || [ "$REBUILD" = true ]; then
    npm install
  fi
  npm run build
  popd >/dev/null
fi

# 6. Resolve HOST and PORT from existing environment or .env safely without bash `source`
# (which clobbers pre-exported variables and breaks on unquoted spaces/special characters;
# backend/config.py loads remaining .env settings via pydantic-settings/python-dotenv with override=False).
if [ -f ".env" ]; then
  if [ -z "${HOST:-}" ]; then
    HOST="$(.venv/bin/python -c 'from dotenv import dotenv_values; print((dotenv_values(".env").get("HOST") or "").strip())')"
  fi
  if [ -z "${PORT:-}" ]; then
    PORT="$(.venv/bin/python -c 'from dotenv import dotenv_values; print((dotenv_values(".env").get("PORT") or "").strip())')"
  fi
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

# Stop any previous SurgRecall uvicorn instance listening on PORT so restarts work cleanly
if command -v lsof >/dev/null 2>&1; then
  OLD_PIDS="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
  for pid in $OLD_PIDS; do
    CMD_LINE="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    if [[ "$CMD_LINE" == *"uvicorn"* && "$CMD_LINE" == *"backend.main:app"* ]]; then
      echo "Stopping previous SurgRecall process (PID $pid) on port $PORT..."
      kill "$pid" 2>/dev/null || true
      sleep 1
    fi
  done
fi

echo "Starting SurgRecall on http://${HOST}:${PORT}"
exec .venv/bin/uvicorn backend.main:app --host "$HOST" --port "$PORT"

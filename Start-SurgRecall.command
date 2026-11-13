#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"
./start.sh
status=$?

if [ "$status" -ne 0 ]; then
  echo ""
  echo "SurgRecall stopped with exit code $status."
  read -r -p "Press Enter to close this window..."
fi

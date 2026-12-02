#!/bin/sh
# Host runner for the shared sparkml CPU budget.
set -eu
case "${1:-}" in
  app|update) module="bot.$1" ;;
  *) exit 2 ;;
esac
guard=/home/gopalira/tronx/dev/docapp/tools/cpu_guard.py
while [ "$(python3 "$guard" --budget | awk '{print $NF}')" -lt 1 ]; do sleep 15; done
"$PWD/.venv/bin/python" -u -m "$module" &
worker=$!
python3 "$guard" --pattern "[p]ython -u -m ${module}$" &
watcher=$!
trap 'kill "$worker" "$watcher" 2>/dev/null || true' EXIT
wait "$worker"

#!/bin/bash
# Start JEPA inference server on port 8001 if not already running.
# Safe to call repeatedly — exits 0 if server already up.
if lsof -ti:8001 > /dev/null 2>&1; then
    echo "[jepa_server] Already running on port 8001"
    exit 0
fi
BOT_DIR="$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")"
mkdir -p "$BOT_DIR/logs"
cd "$BOT_DIR"
nohup venv/bin/python -m agents.jepa.server >> logs/jepa_server.log 2>&1 &
echo "[jepa_server] Started PID $!"

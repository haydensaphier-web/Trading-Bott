#!/usr/bin/env bash
# Nightly pipeline — runs Mon-Fri after bot shutdown at 16:05 ET.
# Cron entry: 30 16 * * 1-5 /root/trading_bot/scripts/nightly_pipeline.sh >> /root/trading_bot/logs/nightly.log 2>&1

set -e
cd /root/trading_bot

echo "=== Nightly pipeline start $(date) ==="

echo "--- 1. Signal validator (check 5-day outcomes) ---"
venv/bin/python -m backtester.signal_validator

echo "--- 2. Backtest runner ---"
venv/bin/python -m backtester.runner

echo "--- 3. Threshold optimizer ---"
venv/bin/python -m backtester.optimizer

echo "--- 4. Meta analyst ---"
venv/bin/python -c "
from agents.meta_analyst import MetaAnalystAgent
report = MetaAnalystAgent().run()
print('Meta analyst complete')
"

echo "--- 5. Governance agent ---"
venv/bin/python -c "
from agents.governance import GovernanceAgent
decisions = GovernanceAgent().run()
print(f'Governance: {len(decisions)} decisions')
for d in decisions:
    print(f'  {d.action.upper()} {d.param}: {d.reason}')
"

echo "=== Nightly pipeline complete $(date) ==="

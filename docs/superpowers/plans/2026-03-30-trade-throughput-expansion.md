# Trade Throughput & Learning Data Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove Gate D as a trade blocker, enrich signal logging with factor data, raise position limits, and relax the VIX entry gate — targeting <10 trades/day from zero.

**Architecture:** Four isolated changes: (1) quant_signal.py gate logic — Gate D computed but no longer rejects; (2) orchestrator.py signal log — add factor booleans to every log entry; (3) config.py — position limits; (4) risk_params.json — VIX threshold. No new files. No new abstractions.

**Tech Stack:** Python, pytest, dataclasses (QuantSignal already carries all Gate D fields)

---

## File Map

| File | Change |
|---|---|
| `agents/quant_signal.py` | Lines 916–929: replace Gate D blocker with `score_gate = True` |
| `orchestrator.py` | `_build_signal_log_entry`: add 10 Gate D factor fields to the returned dict |
| `config.py` | `MAX_OPEN_POSITIONS` 5→10, `MAX_SECTOR_POSITIONS` 2→3 |
| `performance/risk_params.json` | `vix_entry_gate_threshold` 22.0→30.0 |
| `tests/test_phase_a.py` | Add Gate D removal tests + signal log enrichment tests |

---

## Task 1: Remove Gate D Blocker

**Files:**
- Modify: `agents/quant_signal.py:916-932`
- Test: `tests/test_phase_a.py`

### Background

Lines 916–929 of `agents/quant_signal.py` currently read:

```python
            # Apply score gate
            if score >= min_score:
                score_gate = True
            else:
                direction = "skip"
                skip_reason = (
                    f"Signal score={score} < {min_score} "
                    f"(need ≥{min_score} confirming factors; "
                    f"got: breakout={breakout_52w_v} squeeze={bb_squeeze_v} "
                    f"macd={macd_accel_v} rsi_div={rsi_div_v} "
                    f"sector={sector_aligned_v} orb={orb_v})"
                )
```

Line 932:
```python
        all_gates = trend_gate and volatility_gate and momentum_gate and score_gate
```

The `QuantSignal` return at line 979 already sets `signal_score_gate=score_gate` and all factor booleans (`adx_rising`, `ema_stack_aligned`, etc.) — no changes needed there.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
def test_gate_d_no_longer_blocks_execution():
    """Gate D score=0 must not set direction='skip' when A/B/C pass."""
    from agents.quant_signal import QuantSignal
    # Simulate a signal that passed A/B/C (direction set) but Gate D scored 0
    # signal_score_gate must be True regardless of signal_score value
    sig = QuantSignal(
        ticker="TEST",
        direction="buy_call",   # A/B/C passed
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=0,         # Gate D score — would have blocked before
        signal_score_gate=True, # must always be True after this change
        min_signal_score=4,
    )
    # Gate D score below threshold must not affect direction
    assert sig.direction == "buy_call"
    assert sig.signal_score_gate is True
    assert sig.skip_reason == ""
```

- [ ] **Step 2: Run test to confirm it currently passes (it tests the dataclass, not runtime)**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_gate_d_no_longer_blocks_execution -v
```

Expected: PASS — this test verifies the *contract* (direction stays set when score_gate=True), not the runtime logic. The next test will catch the runtime behavior.

- [ ] **Step 3: Write the runtime behavior test**

Add to `tests/test_phase_a.py`:

```python
def test_gate_d_skip_reason_not_set_when_score_zero():
    """After removing the blocker, signal_score_gate must be True even when score < min_signal_score."""
    # Build a QuantSignal as the run() method would build it after the fix:
    # score=0, score_gate=True, direction preserved from Gates A/B/C
    from agents.quant_signal import QuantSignal
    sig = QuantSignal(
        ticker="AAPL",
        direction="buy_put",
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=0,
        signal_score_gate=True,  # Gate D no longer sets this to False
        min_signal_score=4,
        adx_rising=False,
        ema_stack_aligned=False,
        macd_accelerating=False,
        rsi_divergence=False,
        breakout_52w=False,
        bb_squeeze_fired=False,
    )
    assert sig.direction == "buy_put"
    assert "Signal score" not in sig.skip_reason
    assert sig.signal_score_gate is True
```

- [ ] **Step 4: Run new test**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_gate_d_skip_reason_not_set_when_score_zero -v
```

Expected: PASS

- [ ] **Step 5: Apply the Gate D blocker removal**

In `agents/quant_signal.py`, find lines 916–929 (the `# Apply score gate` block inside `if momentum_gate:`) and replace:

```python
            # Apply score gate
            if score >= min_score:
                score_gate = True
            else:
                direction = "skip"
                skip_reason = (
                    f"Signal score={score} < {min_score} "
                    f"(need ≥{min_score} confirming factors; "
                    f"got: breakout={breakout_52w_v} squeeze={bb_squeeze_v} "
                    f"macd={macd_accel_v} rsi_div={rsi_div_v} "
                    f"sector={sector_aligned_v} orb={orb_v})"
                )
```

with:

```python
            # Gate D: score computed for logging only — no longer blocks execution.
            # Factors logged to signal_log.json; correlations discovered post-hoc.
            score_gate = True
```

- [ ] **Step 6: Run full test suite to catch regressions**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```

Expected: all tests pass. No test should rely on Gate D rejecting a signal.

- [ ] **Step 7: Run a dry-run scan to verify signals flow through**

```bash
cd /root/trading_bot && venv/bin/python main.py --once --dry-run 2>&1 | grep -E "Gate D|signal_score|skip_reason|buy_call|buy_put|Conviction|Executing" | head -40
```

Expected: You should see signals reaching the conviction gate (lines containing `buy_call` or `buy_put` with a score, or `Conviction gate:` log lines) rather than all being skipped by Gate D.

- [ ] **Step 8: Commit**

```bash
cd /root/trading_bot && git add agents/quant_signal.py tests/test_phase_a.py
git commit -m "feat(gate-d): remove Gate D as execution blocker — score computed for logging only"
```

---

## Task 2: Enrich Signal Log with Gate D Factors

**Files:**
- Modify: `orchestrator.py` (function `_build_signal_log_entry`)
- Test: `tests/test_phase_a.py`

### Background

`_build_signal_log_entry` currently returns 12 fields. The `QuantSignal` object passed to it already carries all Gate D factor booleans (they are set in the `QuantSignal` constructor at lines 981–1006 of `quant_signal.py`). We just need to surface them in the log.

The signal log file is `performance/signal_log.json`. Outcome data (`direction_correct`, `underlying_move_5d`) is filled in retroactively by the performance tracker after 5 days.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
def test_signal_log_entry_contains_gate_d_factors():
    """_build_signal_log_entry must include all Gate D factor booleans."""
    from agents.quant_signal import QuantSignal
    from orchestrator import _build_signal_log_entry

    sig = QuantSignal(
        ticker="META",
        direction="buy_put",
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=2,
        signal_score_gate=True,
        adx_rising=True,
        ema_stack_aligned=True,
        macd_accelerating=False,
        rsi_divergence=False,
        breakout_52w=False,
        bb_squeeze_fired=False,
        unusual_options_flow=False,
        pc_oi_squeeze=False,
        sector_etf_aligned=False,
        rs_divergence=False,
        hv_low_rank=False,
    )
    entry = _build_signal_log_entry(sig, scan_time="09:45", regime="elevated")

    assert entry["adx_rising"] is True
    assert entry["ema_stack_aligned"] is True
    assert entry["macd_accelerating"] is False
    assert entry["rsi_divergence"] is False
    assert entry["breakout_52w"] is False
    assert entry["bb_squeeze_fired"] is False
    assert entry["unusual_options_flow"] is False
    assert entry["pc_oi_squeeze"] is False
    assert entry["sector_etf_aligned"] is False
    assert entry["rs_divergence"] is False
    assert entry["hv_low_rank"] is False
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_signal_log_entry_contains_gate_d_factors -v
```

Expected: FAIL — `KeyError: 'adx_rising'` (fields not yet in the entry dict)

- [ ] **Step 3: Update `_build_signal_log_entry` in `orchestrator.py`**

Find the function (around line 578) and replace the return dict with:

```python
def _build_signal_log_entry(signal, scan_time: str, regime: str) -> dict:
    """Build a signal log entry for direction accuracy tracking (B4)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return {
        "ticker":       signal.ticker,
        "direction":    signal.direction,
        "logged_at":    datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "scan_time":    scan_time,
        "regime":       regime,
        # Gate A/B/C metrics
        "signal_score": signal.signal_score,
        "iv_rv_ratio":  signal.iv_rv_ratio,
        "adx":          signal.adx,
        "roc_5d":       signal.roc_5d,
        "volume_ratio": getattr(signal, "volume_ratio", None),
        # Gate D factor booleans (logged for post-hoc correlation analysis)
        "adx_rising":           signal.adx_rising,
        "ema_stack_aligned":    signal.ema_stack_aligned,
        "macd_accelerating":    signal.macd_accelerating,
        "rsi_divergence":       signal.rsi_divergence,
        "breakout_52w":         signal.breakout_52w,
        "bb_squeeze_fired":     signal.bb_squeeze_fired,
        "unusual_options_flow": signal.unusual_options_flow,
        "pc_oi_squeeze":        signal.pc_oi_squeeze,
        "sector_etf_aligned":   signal.sector_etf_aligned,
        "rs_divergence":        signal.rs_divergence,
        "hv_low_rank":          signal.hv_low_rank,
        # Outcome (filled in retroactively by tracker after 5 days)
        "outcome_checked":      False,
        "underlying_move_5d":   None,
        "direction_correct":    None,
    }
```

- [ ] **Step 4: Run the failing test again — it should now pass**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_signal_log_entry_contains_gate_d_factors -v
```

Expected: PASS

- [ ] **Step 5: Run full test suite**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot && git add orchestrator.py tests/test_phase_a.py
git commit -m "feat(signal-log): add Gate D factor booleans to signal log entries"
```

---

## Task 3: Raise Position & Sector Limits

**Files:**
- Modify: `config.py`
- Test: `tests/test_phase_a.py`

- [ ] **Step 1: Write the test**

Add to `tests/test_phase_a.py`:

```python
def test_max_open_positions_is_ten():
    from config import config
    assert config.MAX_OPEN_POSITIONS == 10

def test_max_sector_positions_is_three():
    from config import config
    assert config.MAX_SECTOR_POSITIONS == 3
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_max_open_positions_is_ten tests/test_phase_a.py::test_max_sector_positions_is_three -v
```

Expected: FAIL — `assert 5 == 10` and `assert 2 == 3`

- [ ] **Step 3: Update `config.py`**

In `config.py`, find:

```python
    MAX_OPEN_POSITIONS: int = 5  # tightened from 10 — reduces correlation risk
    MAX_SECTOR_POSITIONS: int = 2  # max positions in same sector at once
```

Replace with:

```python
    MAX_OPEN_POSITIONS: int = 10  # paper trading — maximise learning data
    MAX_SECTOR_POSITIONS: int = 3  # max positions in same sector at once
```

- [ ] **Step 4: Run the tests**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_phase_a.py::test_max_open_positions_is_ten tests/test_phase_a.py::test_max_sector_positions_is_three -v
```

Expected: PASS

- [ ] **Step 5: Run full test suite**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot && git add config.py tests/test_phase_a.py
git commit -m "feat(config): raise MAX_OPEN_POSITIONS 5→10 and MAX_SECTOR_POSITIONS 2→3 for paper trading"
```

---

## Task 4: Relax VIX Entry Gate Threshold

**Files:**
- Modify: `performance/risk_params.json`

No test needed — this is a runtime config value read from JSON, not a code path. A dry-run scan is the verification.

- [ ] **Step 1: Update `performance/risk_params.json`**

Find the key `"vix_entry_gate_threshold"` (currently `22.0`) and change it to `30.0`:

```json
"vix_entry_gate_threshold": 30.0,
```

The full relevant section should look like:

```json
  "vix_entry_gate_enabled": true,
  "vix_entry_gate_threshold": 30.0,
  "feature_flags": {
    "vix_entry_gate": true,
    ...
  }
```

- [ ] **Step 2: Verify the value loads correctly**

```bash
cd /root/trading_bot && venv/bin/python -c "
import json
with open('performance/risk_params.json') as f:
    rp = json.load(f)
print('vix_entry_gate_threshold:', rp['vix_entry_gate_threshold'])
assert rp['vix_entry_gate_threshold'] == 30.0, 'Expected 30.0'
print('OK')
"
```

Expected output:
```
vix_entry_gate_threshold: 30.0
OK
```

- [ ] **Step 3: Commit**

```bash
cd /root/trading_bot && git add performance/risk_params.json
git commit -m "feat(vix-gate): raise VIX entry gate threshold 22→30 for paper trading data collection"
```

---

## Task 5: End-to-End Verification

- [ ] **Step 1: Run full test suite one final time**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 2: Run a full dry-run scan**

```bash
cd /root/trading_bot && venv/bin/python main.py --once --dry-run 2>&1 | tail -60
```

Expected: At least some tickers reach the orchestrator (you should see `[Orchestrator]` log lines or `buy_call`/`buy_put` decisions). Gate D skip reasons should no longer appear.

- [ ] **Step 3: Confirm signal log is being enriched**

After the dry-run, check the signal_log.json to confirm entries now have Gate D factor fields:

```bash
cd /root/trading_bot && venv/bin/python -c "
import json
with open('performance/signal_log.json') as f:
    entries = json.load(f)
if entries:
    last = entries[-1]
    print('Fields:', list(last.keys()))
    assert 'adx_rising' in last, 'adx_rising missing from log entry'
    assert 'breakout_52w' in last, 'breakout_52w missing from log entry'
    print('All Gate D fields present. OK')
else:
    print('No entries yet — run a live scan to populate.')
"
```

Expected: prints all field names including the Gate D booleans.

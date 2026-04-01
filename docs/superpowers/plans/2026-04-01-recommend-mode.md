# Recommend Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `--recommend` flag to `main.py` that runs the full scan pipeline, applies all gates, and prints the top 3 ranked candidates to the terminal — no orders placed.

**Architecture:** Three additions to `main.py` only: (1) `_print_recommendations()` pure formatting function, (2) `--recommend`/`--min-dte` CLI args, (3) `recommend_mode`/`min_dte` parameters on `run_scan()` with a DTE-filter + rank + print branch at the end of the function, plus a crisis early-exit gate. `main()` routes `--recommend` directly to `run_scan(dry_run=True, recommend_mode=True, ...)`.

**Tech Stack:** Python asyncio, argparse, Pydantic (`TradeDecision`, `ExecutionResult`).

---

## File Map

| File | Change |
|---|---|
| `main.py` | Add `_print_recommendations()`, add `--recommend`/`--min-dte` args, add `recommend_mode`/`min_dte` to `run_scan()`, add recommend branch + crisis gate inside `run_scan()`, wire `main()` |
| `tests/test_recommend.py` | New — tests for `_print_recommendations()`, CLI args, DTE filter logic |

---

## Task 1: Add `_print_recommendations()` function + tests

**Files:**
- Modify: `main.py` (add function near the other standalone helpers, after `_underlying_price`)
- Create: `tests/test_recommend.py`

- [ ] **Step 1: Create tests/test_recommend.py with failing test**

```python
"""Tests for --recommend mode."""
import sys
from io import StringIO
from unittest.mock import MagicMock, patch


def _make_decision(ticker="NVDA", action="buy_call", score=0.73, reasoning="Strong momentum."):
    d = MagicMock()
    d.ticker = ticker
    d.action = action
    d.bull_bear_score = score
    d.reasoning = reasoning
    return d


def _make_result(
    ticker="NVDA",
    option_symbol="NVDA260417C00150000",
    strike=150.0,
    dte=16,
    premium_per_contract=245.0,
    delta=0.36,
    score=84.2,
):
    r = MagicMock()
    r.ticker = ticker
    r.option_symbol = option_symbol
    r.strike = strike
    r.dte = dte
    r.premium_per_contract = premium_per_contract
    r.delta = delta
    r.score = score
    return r


def test_print_recommendations_shows_top_pick():
    """Output must include ticker, action, conviction, score, and contract details."""
    from main import _print_recommendations
    candidates = [(_make_decision(), _make_result())]

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations(candidates, min_dte=14)

    out = captured.getvalue()
    assert "NVDA" in out
    assert "BUY CALL" in out
    assert "0.46" in out      # conviction = abs(0.73 - 0.50) * 2 = 0.46
    assert "84.2" in out
    assert "150" in out       # strike
    assert "16 DTE" in out
    assert "$2.45" in out     # premium per share = 245/100
    assert "0.36" in out      # delta
    assert "Strong momentum" in out


def test_print_recommendations_no_candidates():
    """When no candidates, output must say no candidates passed."""
    from main import _print_recommendations

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations([], min_dte=14)

    out = captured.getvalue()
    assert "No candidates" in out


def test_print_recommendations_truncates_long_reasoning():
    """Reasoning longer than 120 chars must be truncated with ellipsis."""
    from main import _print_recommendations
    long_reasoning = "X" * 200
    candidates = [(_make_decision(reasoning=long_reasoning), _make_result())]

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations(candidates, min_dte=14)

    out = captured.getvalue()
    assert "..." in out
    # Must not include the full 200-char string
    assert "X" * 121 not in out
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_recommend.py -v
```
Expected: `FAILED` with `ImportError: cannot import name '_print_recommendations' from 'main'`

- [ ] **Step 3: Add `_print_recommendations()` to main.py**

In `main.py`, add this function immediately after the `_underlying_price()` function (around line 869):

```python
def _print_recommendations(candidates: list, min_dte: int = 14) -> None:
    """Print top-N recommend candidates to stdout in a clean human-readable format."""
    SEP = "━" * 44
    print(f"\n{SEP}")
    print(f" BOT RECOMMENDATION — Top 3 (min {min_dte} DTE)")
    print(SEP)

    if not candidates:
        print("\nNo candidates passed the conviction gate.")
        print("Market conditions may not support a trade right now.")
        print(f"{SEP}\n")
        return

    for i, (decision, result) in enumerate(candidates, 1):
        conviction = abs(decision.bull_bear_score - 0.50) * 2
        action_str = "BUY CALL" if decision.action == "buy_call" else "BUY PUT"

        # Parse expiry date from OCC symbol (TICKER + YYMMDD + C/P + strike)
        expiry_str = ""
        if result.option_symbol:
            try:
                from utils.options import parse_occ_ticker as _parse
                from datetime import datetime as _dt2
                ticker_len = len(_parse(result.option_symbol))
                date_part = result.option_symbol[ticker_len:ticker_len + 6]
                expiry_str = _dt2.strptime(date_part, "%y%m%d").strftime("%Y-%m-%d")
            except Exception:
                expiry_str = "unknown"

        premium_per_share = (result.premium_per_contract or 0) / 100
        if result.premium_per_contract:
            premium_str = f"${premium_per_share:.2f}/share (${result.premium_per_contract:.0f}/contract)"
        else:
            premium_str = "N/A"

        reasoning = decision.reasoning or ""
        if len(reasoning) > 120:
            reasoning = reasoning[:120] + "..."

        print(f"\n#{i}  {result.ticker}  {action_str}  |  Conviction: {conviction:.2f}  |  Score: {result.score:.1f}")
        if result.option_symbol:
            print(f"    {result.option_symbol}  |  Strike ${result.strike}  |  Expiry {expiry_str}  ({result.dte} DTE)")
        print(f"    Premium: {premium_str}  |  Delta: {result.delta}")
        print(f"    Reasoning: {reasoning}")

    print(f"\n{SEP}\n")
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_recommend.py -v
```
Expected: all 3 `PASSED`

- [ ] **Step 5: Commit**

```bash
cd /root/trading_bot
git add main.py tests/test_recommend.py
git commit -m "feat: add _print_recommendations() for --recommend output"
```

---

## Task 2: Add `--recommend` and `--min-dte` CLI args + tests

**Files:**
- Modify: `main.py` — `parse_args()` function (around line 108)
- Modify: `tests/test_recommend.py` — append new tests

- [ ] **Step 1: Append failing tests to tests/test_recommend.py**

```python
def test_recommend_arg_parsed():
    """--recommend flag must be parsed to args.recommend=True."""
    import sys
    from unittest.mock import patch
    with patch("sys.argv", ["main.py", "--recommend"]):
        from main import parse_args
        args = parse_args()
    assert args.recommend is True
    assert args.min_dte == 14  # default


def test_min_dte_arg_parsed():
    """--min-dte 21 must parse to args.min_dte=21."""
    import sys
    from unittest.mock import patch
    with patch("sys.argv", ["main.py", "--recommend", "--min-dte", "21"]):
        from main import parse_args
        args = parse_args()
    assert args.min_dte == 21
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_recommend.py::test_recommend_arg_parsed tests/test_recommend.py::test_min_dte_arg_parsed -v
```
Expected: `FAILED` with `AttributeError: Namespace object has no attribute 'recommend'`

- [ ] **Step 3: Add args to parse_args() in main.py**

In `main.py`, find `parse_args()`. It currently ends with:

```python
    parser.add_argument("--backtest-spy-trend", default="bull",
                        choices=["bull", "bear", "unknown"],
                        help="SPY trend context for backtest (default: bull)")
    return parser.parse_args()
```

Add two new arguments before `return parser.parse_args()`:

```python
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Run full scan and print top 3 ranked candidates — no orders placed",
    )
    parser.add_argument(
        "--min-dte",
        type=int,
        default=14,
        dest="min_dte",
        help="Minimum DTE for recommended contracts (default: 14)",
    )
    return parser.parse_args()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_recommend.py::test_recommend_arg_parsed tests/test_recommend.py::test_min_dte_arg_parsed -v
```
Expected: both `PASSED`

- [ ] **Step 5: Run full test suite to confirm nothing broken**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v 2>&1 | tail -10
```
Expected: all pass

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot
git add main.py tests/test_recommend.py
git commit -m "feat: add --recommend and --min-dte CLI args"
```

---

## Task 3: Add recommend_mode to run_scan() + recommend branch + crisis gate + main() wiring

**Files:**
- Modify: `main.py`
  - `run_scan()` signature and body (crisis gate + recommend branch at end)
  - `main()` (route `--recommend` to `run_scan`)

Note: `run_scan()` makes live API calls so it cannot be unit tested in isolation. Integration is verified by a smoke test (Step 5).

- [ ] **Step 1: Add `recommend_mode` and `min_dte` params to `run_scan()`**

In `main.py`, find the `run_scan` function signature:

```python
async def run_scan(dry_run: bool = False, opening_scan: bool = False):
```

Change it to:

```python
async def run_scan(dry_run: bool = False, opening_scan: bool = False, recommend_mode: bool = False, min_dte: int = 14):
```

- [ ] **Step 2: Add crisis early-exit gate for recommend mode**

Inside `run_scan()`, find the regime check block:

```python
    regime = await get_regime()
    if regime.regime == "crisis":
        logger.warning(
            f"[Main] CRISIS REGIME — trading with 15% sizing, directional bias active | {regime.reason}"
        )
```

Add an early return immediately after that `logger.warning(...)` line, inside the `if regime.regime == "crisis":` block:

```python
    regime = await get_regime()
    if regime.regime == "crisis":
        logger.warning(
            f"[Main] CRISIS REGIME — trading with 15% sizing, directional bias active | {regime.reason}"
        )
        if recommend_mode:
            SEP = "━" * 44
            print(f"\n{SEP}")
            print(" BOT RECOMMENDATION")
            print(SEP)
            print("\nCRISIS REGIME active — no recommendations.")
            print("SPY vol elevated, all signals suppressed.")
            print(f"{SEP}\n")
            return
```

- [ ] **Step 3: Add recommend branch at end of run_scan() — before the "Build entries" section**

In `main.py`, inside `run_scan()`, find this line (around line 789):

```python
    winners = candidates  # all survivors execute — buying power is the only remaining cap
```

Immediately after that line, insert the recommend branch:

```python
    # ── Recommend mode — filter by DTE, rank by conviction, print top 3, exit ──
    if recommend_mode:
        dte_filtered = [
            (d, r) for d, r in winners
            if r.dte is not None and r.dte >= min_dte
        ]
        dte_filtered.sort(
            key=lambda pair: abs(pair[0].bull_bear_score - 0.50),
            reverse=True,
        )
        top3 = dte_filtered[:3]
        if not top3 and winners:
            # Survivors exist but none meet min DTE
            print(
                f"\n{len(winners)} candidate(s) passed gates but none had contracts "
                f"with ≥ {min_dte} DTE.\nRun with --min-dte 7 to see shorter-dated options.\n"
            )
        else:
            _print_recommendations(top3, min_dte)
        return
```

- [ ] **Step 4: Wire recommend mode in main()**

In `main.py`, find the `main()` function body:

```python
    reconcile_open_trades()
    if args.once:
        await run_scan(dry_run=args.dry_run, opening_scan=True)
        return
    await run_scheduler(dry_run=args.dry_run)
```

Add the recommend route before `reconcile_open_trades()`:

```python
    if args.recommend:
        await run_scan(dry_run=True, recommend_mode=True, min_dte=args.min_dte)
        return

    reconcile_open_trades()
    if args.once:
        await run_scan(dry_run=args.dry_run, opening_scan=True)
        return
    await run_scheduler(dry_run=args.dry_run)
```

- [ ] **Step 5: Verify imports and syntax**

```bash
cd /root/trading_bot && venv/bin/python -c "import main; print('OK')"
```
Expected: `OK` (no import errors, no syntax errors)

- [ ] **Step 6: Run full test suite**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v 2>&1 | tail -10
```
Expected: all pass

- [ ] **Step 7: Smoke test — verify help text shows new args**

```bash
cd /root/trading_bot && venv/bin/python main.py --help
```
Expected: output contains `--recommend` and `--min-dte`

- [ ] **Step 8: Commit**

```bash
cd /root/trading_bot
git add main.py
git commit -m "feat: add recommend_mode to run_scan() and wire --recommend in main()"
```

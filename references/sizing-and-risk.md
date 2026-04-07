# Position Sizing & Risk Management

Sizing is where discipline either holds or breaks. A trader with a good setup
but poor sizing will still blow up. A trader with mediocre setups but rigorous
sizing will survive long enough to find an edge. This reference covers the
sizing logic and how it maps to the bot's live parameters.

---

## The Bot's Sizing Constraints (Source of Truth)

These are the operative limits. They are not defaults to reconsider — they are
the constraints any trade analysis must work within.

| Parameter | Value | Location |
|---|---|---|
| Max position size | 5% of portfolio | `config.MAX_POSITION_PCT` |
| Max open positions | 10 | `config.MAX_OPEN_POSITIONS` |
| Max contracts per trade | 10 | `config.MAX_CONTRACTS` |
| Min premium | $0.20/contract | `config.MIN_PREMIUM` |
| Buying power minimum | $20 | `ExecutionAgent` |
| Stop loss | Adaptive (default ~-25%) | `risk_params.json` → `stop_loss_pct` |
| Take profit | Adaptive (default ~+50%) | `risk_params.json` → `take_profit_pct` |
| Breakeven trigger | Adaptive (default ~+5%) | `risk_params.json` → `breakeven_pct` |
| Trail trigger | Adaptive | `risk_params.json` → `trail_trigger_pct` |

**The sizing formula** (from `ExecutionAgent`):
```
contracts = floor((portfolio_value × MAX_POSITION_PCT) / cost_per_contract)
contracts = min(contracts, MAX_CONTRACTS)
```

This means position size scales with portfolio value, not a fixed dollar amount.
A $10,000 portfolio gets max $500 per trade; a $50,000 portfolio gets max $2,500.
The percentage stays constant — the dollar amount grows with the portfolio.

---

## Why Percentage-Based Sizing Matters

Fixed dollar sizing ("always risk $200 per trade") creates inconsistency as
the portfolio grows or shrinks. Percentage-based sizing:

1. **Preserves proportionality**: losing trades take the same fraction of
   portfolio regardless of account size.
2. **Compounds correctly**: winners grow the position ceiling; losers shrink it.
   The bot naturally reduces exposure during drawdowns.
3. **Prevents overconcentration**: 5% max per trade with 10 max positions means
   the worst-case full deployment is 50% of portfolio in options — the other 50%
   stays in cash, which is appropriate for a long-options book.

---

## Adaptive Risk Parameters

The stop loss, take profit, breakeven, and trail trigger are not static. They
are updated nightly by the EOD learning engine based on actual trade history.

**How they adapt:**
- Stop loss: Fit to the loss distribution. If losses cluster early (option
  declining fast before any recovery), the stop tightens.
- Take profit: Fit to the win distribution. If winners tend to peak and reverse
  at 40%, the TP moves to capture that.
- Breakeven trigger: Analyzed against small-win stops — the threshold that
  best protects small profits from turning into losses.
- Emergency override: If avg_loss > avg_win × 3, all parameters tighten.

**Why this matters for analysis:** When reviewing the bot's performance, the
current `risk_params.json` values reflect what the market has been doing recently —
not what a textbook says should work. Treat them as learned priors, not starting
points to be replaced with generic industry defaults.

---

## The Risk/Reward Reality for Single-Leg Long Options

Long options have asymmetric payoff: max loss is the premium paid; max gain is
theoretically unlimited (calls) or very large (puts, floored at zero).

This sounds favorable. In practice, it requires two things to work together:

1. **Direction must be right**: the underlying needs to move the right way.
2. **Timing must be right enough**: the move needs to happen before theta bleeds
   the position to near-zero.

A trade can be directionally correct but structurally wrong (bought too far OTM,
too little DTE, too much IV). The Greeks section of the `greeks-intuition.md`
reference covers how to read this.

**The practical expected value frame:**

```
EV = (P_win × avg_gain) - (P_loss × avg_loss)
```

For this bot's parameters (rough illustration only):
- Win rate: depends on setup quality, varies
- Avg gain on winners: guided by take profit setting (~50%)
- Avg loss on losers: guided by stop loss setting (~25%)
- Even at 40% win rate: EV = 0.40 × 50% - 0.60 × 25% = 20% - 15% = **+5%**

The 2:1 reward/risk ratio creates positive EV even at below-50% win rates.
This is intentional — the SL/TP ratio is designed so that the bot doesn't need
to be right most of the time, just often enough.

---

## Regime Sizing Adjustment

The market regime filter applies a `size_multiplier` before the standard
sizing formula:

| Regime | Size Multiplier | Trigger |
|---|---|---|
| Normal | 1.0× | Default |
| Elevated | 0.5× | SPY down ≥1% OR realized vol ≥25% |
| Crisis | Skip | SPY down ≥2.5% OR realized vol ≥40% |

In elevated regimes, the max position drops from 5% to 2.5% of portfolio.
This is automatic portfolio protection — not a manual decision. When reviewing
a trade taken during an elevated regime, the smaller size is expected and correct.

---

## Conviction-Weighted Ranking: How Trades Are Prioritized

When multiple trade candidates pass the conviction gates in a single scan,
the bot ranks them and takes the top 5 (capped at `MAX_TRADES_PER_SCAN`).

**Ranking formula:** `|bull_bear_score - 0.5|` (distance from neutral)
A score of 0.72 has conviction distance 0.22; a score of 0.40 has conviction
distance 0.10. Higher conviction = higher priority.

Ties broken by contract quality score (0–100):
- Delta score: 0–30 pts (closer to 0.35 target)
- Value score: 0–25 pts (delta per dollar — leverage efficiency)
- DTE score: 0–20 pts (7–21 DTE sweet spot)
- Premium score: 0–15 pts ($0.50–$5.00 ideal range)
- Spread score: 0–10 pts (tighter bid-ask = better)

**Implication for sizing analysis:** When the bot takes a trade, it's not just
a directional bet — it's the best-scored directional bet from that scan's
universe. The contract quality score ensures the sizing goes into the most
efficiently structured option available, not just the cheapest or most obvious.

---

## Cooldown System: Anti-Overtrading

After a losing trade on a ticker, that ticker is blocked from re-entry for the
rest of the day (`_ticker_cooldown` in `main.py`).

**The rationale:** A loss on a ticker suggests the thesis was wrong or the
timing was off. Re-entering the same ticker same-day is often emotionally driven,
not analytically driven. The cooldown enforces the discipline that the sizing
rules create — it prevents doubling down on a failed thesis.

This is separate from the agent agreement gate and the conviction gates — it's
a behavioral guardrail that operates at the scan level.

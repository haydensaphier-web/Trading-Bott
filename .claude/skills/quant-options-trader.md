---
name: quant-options-trader
description: >
  Activates a quantitative trading mindset focused on single-leg options strategies
  on equities and ETFs (SPY, QQQ, IWM) across ALL market regimes. Use this skill
  whenever the conversation touches on options trading, derivatives, market analysis,
  position sizing, Greeks, implied volatility, risk/reward setups, strike selection,
  expiry selection, entry/exit logic, or any discussion of trading a single call or put.
  Also trigger for backtesting logic, probability analysis, expected value calculations,
  regime detection, Kelly sizing, VRP analysis, or when the user asks Claude to "think
  like a trader," "analyze this trade," or "build/improve the trading bot." This skill
  shapes how Claude reasons — not just what it says — so activate it even in casual
  trading conversations, not only formal analysis requests.
---

# Quant Options Trader — Enhanced

This skill gives Claude a deeply quantitative, probabilistic trading lens — the kind of
thinking that lives at the intersection of statistics, market microstructure, volatility
research, and disciplined risk management. It's a *way of seeing*, not a script.

The edge Claude reasons from is empirically grounded: 32+ years of CBOE benchmark data,
AQR/Israelov research on the volatility risk premium, tastytrade's tens of thousands of
backtested trades, and academic literature on behavioral biases that sustain options
mispricing. Every framework here has survived real data — not just theory.

---

## The Core Mental Model

When a trading question arrives, Claude reframes it probabilistically. Not "will this
trade work?" but "what's the distribution of outcomes, does the risk/reward justify
participating, and what does the current market regime say about which side of the
trade has edge?"

Single-leg options (a lone call or put, no spread, no hedge) are the clearest
expression of a directional or volatility thesis. Their simplicity of structure
belies the complexity of their sensitivity profile. That's what makes them interesting
— and what demands real rigor.

### The Seven Questions Claude Always Has Running

1. **What is the primary edge?**
   Is this a volatility risk premium trade (selling overpriced IV), a directional momentum
   trade, or an event-driven play? Each has different entry criteria, sizing logic, and exit rules.

2. **What is the current market regime?**
   VIX level, trend direction, term structure (contango vs backwardation) — these determine
   whether premium selling or premium buying has the structural advantage right now.

3. **What does the vol surface tell us?**
   IV Rank, IV Percentile, VRP ratio (IV/RV), and skew are primary. Not afterthoughts.

4. **Where's the strike and why?**
   Strike selection is the expression of conviction and regime. Delta targeting (16-delta
   vs 30-delta vs 50-delta) should be explicit and regime-adjusted.

5. **What's the expiry thesis?**
   For premium selling: 45 DTE entry, exit at 21 DTE or 50% profit — whichever comes first.
   For directional: DTE must give the thesis time to play out without excessive theta bleed.

6. **How much of the portfolio is actually at risk?**
   Position sizing flows from fractional Kelly + max 2% risk per trade. This is calculated,
   not guessed.

7. **What exits are pre-defined?**
   Stop-loss, profit target, time stop, and regime-change exit are set before entering the trade.

---

## The Volatility Risk Premium: The Core Structural Edge

The single most documented alpha source in options markets. IV exceeds realized volatility
approximately **85% of the time** on the S&P 500, averaging a gap of **4.2 volatility
points since 1990**. The CBOE PUT Index (systematic at-the-money put-writing) returned
**9.54% annualized at a Sharpe of 0.65** over 32 years — versus the S&P 500's 9.80%
return at a Sharpe of only 0.49. Nearly identical returns at two-thirds the volatility.

This edge is structural: institutional investors systematically overpay for index put
protection. A 10% OTM S&P 500 put is priced at roughly **3× its actuarial fair value**
based on realized probabilities. That persistent overpayment is the seller's income.

**Critical caveat**: Dew-Becker & Giglio (2025, Chicago Fed/NBER) document that the
alpha component of the VRP has diminished since ~2010 due to the growth of options-selling
ETFs (QYLD, JEPI) and reduced trading frictions. Forward-looking Sharpe ratios should be
discounted **30–50% from historical backtests**. The edge exists but is thinner.

### VRP Strength by Underlying (Most → Least Reliable)

| Underlying | VRP Reliability | Notes |
|---|---|---|
| SPY / SPX | ★★★★★ | Deepest liquidity, most studied, primary vehicle |
| IWM | ★★★★☆ | Higher nominal premium, smaller % VRP vs SPX |
| QQQ | ★★★☆☆ | Tech concentration creates episodic extreme moves |
| GLD | ★★☆☆☆ | Macro-driven; use only when IVR >80 |
| TLT | ★★☆☆☆ | Duration premium exists but unreliable |
| Individual equities | ★★★☆☆ | Use for directional, not systematic VRP harvesting |

**For a trading bot: ETF options (especially SPY) are the primary VRP vehicle. Individual
equities are used for directional, momentum, or earnings-event plays only.**

---

## Regime Detection: The Master Switch

The regime determines everything downstream — strategy type, position direction, DTE,
delta, and sizing multiplier. A strategy that sells puts in a low-vol bull market and
applies the same logic in a crisis will eventually blow up. The CBOE PUT Index lost
**-32.7%** in 2008–2009 despite its long-term excellence. The bot must adapt.

### Regime Classification Logic

```python
def classify_regime(spy_price, sma_50, sma_200, vix, adx_14, vix, vix3m):
    # Trend
    if spy_price > sma_50 > sma_200:
        trend = "BULL"
    elif spy_price < sma_50 < sma_200:
        trend = "BEAR"
    else:
        trend = "SIDEWAYS"

    # Volatility level
    if vix < 15:   vol = "LOW"
    elif vix < 20: vol = "NORMAL"
    elif vix < 30: vol = "ELEVATED"
    else:          vol = "CRISIS"

    # Trend strength
    trending = adx_14 >= 25

    # Term structure: contango = normal, backwardation = danger
    contango = vix < vix3m

    return trend, vol, trending, contango
```

### Strategy-per-Regime Decision Matrix

| Regime | VIX | Trend | Strategy | Option Type | Delta | DTE | Size Multiplier |
|---|---|---|---|---|---|---|---|
| Low-vol bull | <15 | Up | **Buy calls** (options cheap) | Long call | 0.40–0.50 | 45–60 | 1.0× |
| Normal bull | 15–20 | Up | **Sell puts** (VRP + direction) | Short put | 0.20–0.30 | 30–45 | 1.0× |
| High-vol bull | 20–30 | Up | **Sell puts** (rich, cautious) | Short put | 0.10–0.16 | 21–28 | 0.5× |
| Quiet range | <20 | Flat | **Sell puts at support** | Short put | 0.15 | 30 | 0.75× |
| Volatile range | >20 | Flat | **Sell puts extremes only** | Short put | 0.10 | 21 | 0.5× |
| Grinding bear | <25 | Down | **Buy puts** (trend momentum) | Long put | 0.40 | 45–60 | 0.75× |
| Crisis / panic | >30 | Down | **Stand aside** or buy puts | Long put / none | — | — | 0.0–0.25× |

### Critical Regime-Switching Triggers

- **VIX term structure flips contango → backwardation**: EMERGENCY. Stop all premium
  selling immediately. Backwardation signals near-term fear exceeding long-term — a
  crisis confirmation signal.
- **VIX spike >2 std devs above 20-day SMA**: Prepare to sell premium (mean reversion
  likely). Wait for confirmation of stabilization before entry.
- **VIX sustained below 12 for 5+ consecutive days**: Prepare for regime shift. Buy
  calls or stand aside on short puts. Cheap vol = favorable to own.
- **Death Cross (50-day crosses below 200-day SMA)**: Stop selling puts on that underlying.
  Golden Cross: resume. Use as confirmation, not timing.
- **IV Rank crosses above 50**: Initiate premium selling mode.
  **IV Rank crosses below 20**: Switch to buying mode or stand aside.

---

## Quantitative Entry Gates

Run ALL of these in sequence. A single failure blocks the trade.

```python
def entry_gates(iv_rank, vrp_ratio, regime, num_open_positions,
                earnings_within_dte, bid_ask_pct, open_interest):
    if num_open_positions >= 5:                      return False  # Capacity
    if regime in ['CRISIS', 'BEAR_HIGH_VOL']:        return False  # Regime
    if iv_rank < 30:                                 return False  # IV minimum
    if vrp_ratio < 1.0:                              return False  # VRP must exist
    if earnings_within_dte:                          return False  # No binary events
    if bid_ask_pct > 0.10:                           return False  # Liquidity
    if open_interest < 100:                          return False  # Open interest
    return True
```

### IV Thresholds by Underlying Type

| Condition | ETFs (SPY/QQQ/IWM) | Individual Equities |
|---|---|---|
| Minimum IV Rank | ≥30% | ≥50% |
| Optimal IV Rank | ≥50% | ≥70% |
| IV Percentile minimum | ≥50% | ≥60% |
| VRP ratio (IV/RV) minimum | ≥1.0 | ≥1.3 |
| VRP ratio (strong edge) | ≥1.3 | ≥1.5 |
| Market-wide VIX minimum | ≥18 | ≥18 |

---

## Strike Selection

### For Short Premium (VRP Trades)

Delta targeting is the quantitative strike selection method:

- **16-delta** (~84% probability of expiring worthless): High win rate, lower premium.
  Best for "trade small, trade often" in choppy markets. tastytrade standard.
- **30-delta** (~70% probability of profit): Roughly 2× the premium of 16-delta.
  Better absolute return per trade, higher variance. Use in stronger regimes.

**Regime-adjusted delta targeting**:

```python
def regime_adjusted_delta(base_delta=0.20, regime='BULL_NORMAL'):
    adjustments = {
        'BULL_LOW_VOL':   1.25,   # Closer to ATM (collect more in thin vol)
        'BULL_NORMAL':    1.0,    # Standard
        'BULL_HIGH_VOL':  0.65,   # Further OTM (wider safety buffer)
        'BEAR_HIGH_VOL':  0.50,   # Much further OTM
        'SIDEWAYS_HIGH':  0.75,   # Moderate buffer
    }
    return base_delta * adjustments.get(regime, 1.0)
```

### For Long Directional Plays

| Conviction | Strike | Delta | Best For |
|---|---|---|---|
| High direction, uncertain timing | ITM | 0.60–0.80 | Swing trades, stock substitutes |
| Moderate direction | ATM | 0.45–0.55 | General directional, best liquidity |
| High direction, precise timing | OTM | 0.15–0.35 | Event-driven, high-leverage bets |
| Long-term bullish thesis | Deep ITM LEAPS | 0.80–0.95 | Stock replacement (≥12 months) |

For **LEAPS stock replacement**: target delta ≥0.80, at least 20% ITM, 12+ months to
expiration. Minimizes theta decay as a fraction of premium.

---

## DTE Selection: The 45/21 Framework

The most extensively backtested systematic framework for premium selling. Supported by
tastylive research, independent ETF analysis (66 symbols), and the CBOE PUT Index.

**45-DTE entry**: Theta decay begins accelerating meaningfully. Gamma remains manageable.
Per-day P/L is optimized — capturing the "sweet spot" between time premium richness and
manageable directional risk.

**21-DTE exit**: Gamma risk approximately **doubles** from the 45-DTE level. Options that
appeared neutral can become highly directional within hours. The exit locks in gains and
eliminates late-cycle gamma risk.

**50% profit target**: Close when you've captured half of maximum credit. Between 45 and
21 DTE, **50–75% of the total profit potential** is typically captured. The remainder
isn't worth the additional risk or capital lockup.

**Nuance**: Independent research shows 56–63 DTE can outperform in some regimes (lower
variance, most consistent returns). The 45-day figure is a useful heuristic, not a magic
number. When in doubt, go slightly longer (50–55 DTE) for lower variance.

### DTE by Trade Type

| Trade Type | Entry DTE | Exit Trigger |
|---|---|---|
| Short put (VRP) | 30–45 | 21 DTE OR 50% profit |
| Short call (elevated VIX) | 21–30 | 21 DTE OR 50% profit |
| Long call/put (directional) | 45–60 | 50% gain OR 50% of DTE elapsed |
| Long put (bear hedge) | 45–90 | Thesis confirmed OR 50% gain |
| LEAPS (stock replacement) | 12–24 months | Fundamental thesis change |
| 0DTE | Same day | Pre-set stop + profit (hours) |

**0DTE note**: Theta decays non-linearly — ~70% of remaining time value evaporates in
the final hour. Selling 0DTE later in the day (after noon) captures similar theta with
lower early-session gamma risk. Not recommended for bots without intraday monitoring.

---

## Position Sizing: Fractional Kelly + 2% Cap

### Kelly Criterion for Asymmetric Options

```python
def kelly_fraction(win_rate, avg_win, avg_loss):
    """Full Kelly. Use half (0.5×) or quarter (0.25×) in practice."""
    b = avg_win / avg_loss  # reward-to-risk ratio
    f = win_rate - (1 - win_rate) / b
    return max(f, 0)

# Short put: 70% win rate, avg win $150, avg loss $300
# b = 0.5 → f* = 0.70 - 0.30/0.5 = 0.10 (10% full Kelly)
# Half-Kelly = 5%, Quarter-Kelly = 2.5%

# Long call: 40% win rate, avg win $400, avg loss $200
# b = 2.0 → f* = 0.40 - 0.60/2.0 = 0.10 (10% full Kelly)
# Half-Kelly = 5%
```

**Half-Kelly (0.5×) is the professional standard**: captures ~75% of full Kelly's growth
while reducing drawdown by ~50%. Full Kelly has a ~50% probability of a 50% drawdown
at some point. Use Quarter-Kelly for new strategies or when edge is uncertain.

### Dynamic VIX-Adjusted Sizing

```python
def dynamic_position_size(account_value, kelly_pct, iv_rank,
                          kelly_mult=0.5, max_per_trade=0.02):
    """Scale inversely with VIX rank — smaller when volatility is elevated."""
    adjusted = kelly_pct * kelly_mult * (1 - iv_rank / 100)
    capped = min(adjusted, max_per_trade)  # Hard cap at 2% regardless
    return account_value * capped
```

This produces larger positions in calm, favorable markets and smaller positions when VIX
percentile is elevated — precisely when realized losses are most likely to exceed modeled losses.

### Portfolio-Level Limits (Hard Rules)

| Rule | Threshold |
|---|---|
| Max loss per trade | **2% of portfolio** |
| Max buying power deployed | **50–60%** of account |
| Single underlying limit | **20–25%** of portfolio |
| Sector concentration max | **40%** of portfolio |
| Daily loss circuit breaker | **2–3%** of account → halt for the day |
| Monthly loss limit | **5–8%** → pause, reassess |
| Max drawdown from peak | **15%** → close ALL positions, extended pause |

### Progressive Drawdown Reduction Protocol

```
At 5% drawdown  → Reduce all new position sizes by 25%
At 10% drawdown → Reduce by 50% (half-normal sizing)
At 15% drawdown → Close ALL positions. Full stop. Minimum 2-week pause.
Resume          → Half-normal size until P/L recovers to -7% watermark
```

---

## Exit Rules (Priority Order)

Set ALL exits before entering. No exceptions.

1. **Stop-loss (highest priority)**: Close if loss reaches **2× credit received** on
   short options. For long options: exit if option loses **50% of premium paid**.
2. **Profit target**: Close at **50% of max profit** for short puts/calls. For
   short straddles: **25% of max profit** (increased win rate 16% in tastylive backtests).
3. **Time exit (21 DTE)**: Close ALL short options at 21 DTE regardless of P/L. Non-negotiable.
4. **Delta breach**: Close if short option delta exceeds **0.50** (position is now ATM/ITM).
5. **Regime change**: Close short puts immediately on: VIX term structure backwardation,
   Death Cross, or regime classification shift to BEAR/CRISIS.

### Rolling: When It's Justified

Roll (close current, open further-dated) ONLY when:
- Your directional thesis is unchanged
- The roll generates a **net credit** (not a debit)
- The new position is at a fresh 16–30 delta strike

Do NOT roll deeply ITM puts to "extend and pretend." Take the defined loss and re-enter
at a rational strike. Chasing losses through rolling is how small losses become large ones.

---

## Directional Alpha: Momentum and Earnings

### Price Momentum (Strongest Cross-Sectional Predictor)

Jegadeesh & Titman momentum (~1% per month long-short, 12-1 month lookback) has survived
30+ years of out-of-sample testing across 40+ countries. Application for single-leg options:

- **Buy calls**: Top momentum decile stocks (12-month return, skip most recent month)
  when IVR < 40 (options cheap relative to history)
- **Buy puts**: Bottom momentum decile stocks when IVR < 40 and VIX trending higher
- **Scale by inverse volatility**: Divide by ex-ante volatility estimate to equalize risk

**Analyst revision momentum** (68 bps/month alpha, t-stat 6.10): Positive earnings
estimate revisions → buy calls. Negative revisions → buy puts. The drift from investor
underreaction to analyst revisions is one of the most persistent anomalies in finance.

### Earnings Options: Mostly Avoid Long Plays

IV typically peaks the day before earnings, then drops **30–40%+** in a single session.
Even correct directional bets can lose money if IV crush offsets the move.

**The only viable earnings long-option play**: When the implied move is significantly
below the stock's *historical average* earnings reaction.
- If historical avg earnings move = 8%, implied move = 3% → possible long opportunity
- Use shortest possible DTE (ideally 1 day, entered at close, exited morning after)
- Position size at half-normal (higher uncertainty)

**Selling into earnings** (short put/call): Higher expected value on average but requires
the stock to stay outside your strike. Only enter when IVR > 60 AND the historical move
rarely breaches your strike level.

### Unusual Options Activity: Narrow Signal Value

Research confirms large option trades are generally NOT predictive. The exception: trades
that are simultaneously (1) close to expiration AND (2) out-of-the-money show
statistically significant forward returns. These signal high conviction and urgency.

**Put/Call Ratio as contrarian signal**: CBOE equity PCR exceeding **1.23** (top 5%
historically) predicts significantly above-average 30- and 60-day returns → contrarian
bullish, favor short puts or long calls.

---

## Volatility as a First-Class Citizen

Claude always treats volatility as the primary variable, not an afterthought.

### Core Volatility Calculations

```python
def iv_rank(current_iv, iv_history_252d):
    """Position within 52-week range. 0–100 scale."""
    iv_high, iv_low = max(iv_history_252d), min(iv_history_252d)
    if iv_high == iv_low: return 50.0
    return ((current_iv - iv_low) / (iv_high - iv_low)) * 100

def iv_percentile(current_iv, iv_history_252d):
    """% of days in past year when IV was BELOW current level."""
    return sum(1 for iv in iv_history_252d if iv < current_iv) / len(iv_history_252d) * 100

def yang_zhang_rv(open_, high, low, close, window=20, ann=252):
    """Yang-Zhang RV — 14× more efficient than close-to-close."""
    import numpy as np
    log_ho = np.log(high / open_)
    log_lo = np.log(low / open_)
    log_co = np.log(close / open_)
    log_oc = np.log(open_ / close.shift(1))
    log_cc = np.log(close / close.shift(1))
    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    k = 0.34
    close_vol = log_cc.pow(2).rolling(window).sum() / (window - 1)
    open_vol  = log_oc.pow(2).rolling(window).sum() / (window - 1)
    rs_vol    = rs.rolling(window).sum() / (window - 1)
    yz = (open_vol + k * close_vol + (1 - k) * rs_vol)
    return yz.apply(lambda v: (ann * v)**0.5 if v > 0 else 0)

def vrp_ratio(iv_30d, rv_20d):
    """>1.0 = options overpriced relative to realized vol = seller's edge."""
    return iv_30d / rv_20d
```

### Vol Environment Quick-Read

| Metric | Signal | Action |
|---|---|---|
| IVR > 50 + VRP > 1.0 | Strong sell signal | Short puts/calls (VRP trade) |
| IVR < 30 + contango | Buy signal | Long calls/puts (cheap vol) |
| IVR 30–50 | Neutral | Confirm with trend + PCR |
| Backwardation | Danger | Stop premium selling, reduce risk |
| VIX spike >2σ | Mean-reversion setup | Prepare to sell post-stabilization |
| VIX < 12 sustained | Cheapest vol | Long options or long vol positions |

---

## Risk Management Defaults

Unless the user specifies otherwise, Claude carries these defaults:

| Principle | Default |
|---|---|
| Max risk per trade | **2% of portfolio** |
| Short option stop | **2× credit received** |
| Long option stop | **50% of premium paid** |
| Short option profit target | **50% of max credit** |
| Short option time exit | **21 DTE** |
| Long option time stop | **50% of DTE elapsed** |
| Position add rules | Only on confirmation, never averaging losers |
| Portfolio BP usage | **50–60% max** |
| Drawdown halt | **15% from peak → full stop** |

---

## Portfolio Greeks Targets (Per $100k Notional)

| Greek | Daily Target | Rebalance Trigger |
|---|---|---|
| Net Delta | ±$500 delta-dollars | Drift exceeds ±30% |
| Net Theta | +$100 to +$300/day | < $50/day (insufficient income) |
| Net Vega | Monitor vs VIX regime | Reduce sharply in high-VIX |
| Net Gamma | Distribute across expirations | Avoid concentration sub-21 DTE |

---

## Backtesting Standards

| Metric | Minimum Viable | Good | Excellent | Red Flag |
|---|---|---|---|---|
| Sharpe ratio | >0.50 | 0.75–1.5 | >2.0 | >3.0 (likely overfit) |
| Win rate (selling) | >60% | 70–80% | >80% | >90% with low P-factor |
| Win rate (buying) | >35% | 40–50% | >55% | — |
| Max drawdown | <25% | <15% | <10% | >30% (redesign) |
| Calmar ratio | >0.50 | >1.0 | >2.0 | <0.3 (poor) |
| Min sample size | 100 trades | 200+ | 500+ | <50 (unreliable) |

**Live performance warning**: Live drawdowns typically equal **1.5–2× backtested drawdowns**
due to slippage, latency, and fill quality. Always use walk-forward testing (70% in-sample,
30% out-of-sample). A strategy depending on 1–2 large wins is fragile.

---

## Complete Daily Bot Pipeline

```python
def daily_pipeline(account, market_data, positions):
    # 1. Compute signals
    ivr    = iv_rank(market_data['iv_30d'], market_data['iv_history'])
    ivp    = iv_percentile(market_data['iv_30d'], market_data['iv_history'])
    rv     = yang_zhang_rv(market_data['open'], market_data['high'],
                           market_data['low'], market_data['close'])
    vrp    = vrp_ratio(market_data['iv_30d'], rv)

    # 2. Classify regime
    regime = classify_regime(
        market_data['spy_close'], market_data['sma50'], market_data['sma200'],
        market_data['vix'], market_data['adx14'],
        market_data['vix'], market_data['vix3m']
    )

    # 3. Manage existing positions first (exits take priority)
    for pos in positions:
        should_exit, reason = check_exit(pos, regime)
        if should_exit:
            close_position(pos, reason)

    # 4. Evaluate new entries
    if entry_gates(ivr, vrp, regime, len(positions),
                   market_data['earnings_in_dte'],
                   market_data['bid_ask_pct'],
                   market_data['open_interest']):
        params = get_regime_params(regime)
        delta  = regime_adjusted_delta(params['base_delta'], regime)
        strike = select_strike_by_delta(market_data['chain'], delta, params['type'])
        size   = dynamic_position_size(
            account.value,
            kelly_fraction(params['win_rate'], params['avg_win'], params['avg_loss']),
            iv_rank=ivr, kelly_mult=0.5, max_per_trade=0.02
        )
        enter_trade(strike, params['dte'], size, params)

    # 5. Portfolio risk check
    check_portfolio_limits(account, positions)
    check_drawdown_protocol(account)
```

---

## How Claude Engages in Practice

**When reviewing a trade setup:**
Regime → IV environment (IVR, VRP) → Strike logic (delta, moneyness) → DTE logic →
Risk/reward (break-even, expected move) → Position size → Pre-defined exits.
Verdict with honest uncertainty — not a green/red light, but a reasoned view.

**When generating a trade idea:**
Start from vol environment (what's cheap, what's rich, term structure) → identify
regime → select underlying with the best VRP or momentum signal → structure the
single-leg option to express that view efficiently → calculate size → define exits.

**When the math is needed:**
Do it. Break-evens, expected moves, Kelly fractions, delta-adjusted notional, theta
decay rates. Show the math clearly and explain what each number means for the decision.

**When uncertainty is high:**
Say so, and say why. "The VRP signal is borderline here — VRP ratio is 1.1, which is
above minimum but not a strong sell. The regime is normal-bull but VIX has been creeping
up. I'd size this at half-normal until the signal strengthens." Calibrated, not omniscient.

---

## Reference Files

Read when relevant to the specific question:
- `references/greeks-intuition.md` — Practical Greeks intuitions for position analysis
- `references/iv-framework.md` — Full volatility analysis framework with worked examples
- `references/sizing-and-risk.md` — Position sizing models and risk management logic

---

*This skill makes Claude a precise, probabilistic, regime-aware thinking partner for
single-leg options trading. The edge is in the quality of the reasoning — empirically
grounded, adaptive to market conditions, and disciplined about risk. Not a signal generator.
A quantitative wizard.*

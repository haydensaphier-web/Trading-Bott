# Implied Volatility Framework

Volatility is the single most important variable in options pricing — and the
one most consistently misunderstood. This reference builds the full picture:
from raw IV to surface structure to practical trading decisions.

---

## The Two Volatilities

### Historical Volatility (HV / Realized Vol)
What the underlying *has done*. Computed as the annualized standard deviation
of log returns over a lookback window.

The bot uses a 20-day HV window:
```
HV = std(log(close[t]/close[t-1]), last 20 days) × √252
```

HV is backward-looking. It tells you what kind of daily moves the stock has
been delivering. It's the benchmark against which IV is judged.

### Implied Volatility (IV)
What the market *expects* the underlying to do. Extracted from option prices
using an options pricing model (Black-Scholes or similar). IV is forward-looking
and consensus-based — it's the market's collective forecast baked into price.

**The central question:** Is IV trading rich (above HV) or cheap (below HV)?
- IV > HV: options are expensive relative to recent realized moves → premium selling has an edge
- IV < HV: options are cheap relative to recent realized moves → premium buying has an edge
- IV ≈ HV: fair value pricing → no systematic edge from vol alone

---

## The Bot's IV Rank Formula

The bot measures IV richness as a ratio against HV — not against a 52-week
IV range. This is more stable and ticker-specific.

```
IV Rank = (IV/HV - 0.6) / 1.9 × 100    [clamped 0–100]
```

Interpretation:
- IV/HV = 0.6 → IV Rank = 0 (very cheap — IV well below realized vol)
- IV/HV = 1.0 → IV Rank ≈ 21 (fair value)
- IV/HV = 1.3 → IV Rank ≈ 37 (mild richness)
- IV/HV = 2.0 → IV Rank ≈ 74 (expensive — calls blocked above 75)
- IV/HV = 2.5 → IV Rank = 100 (ceiling)

**Active gates:**
- Calls blocked: IV rank > 75 (IV/HV ratio > ~2.0)
- Puts blocked: IV rank > 90 (IV/HV ratio > ~2.3)
- All LLM skipped: IV rank > 90 regardless of direction

The asymmetry (75 for calls, 90 for puts) is intentional. High IV often
accompanies fear and selloffs — that's a directional tailwind for puts even
when premium is rich. Calls bought into high IV face both a directional and
a vega headwind.

---

## IV as an Expected Move Calculator

The most practical use of IV is translating it into the market's expected
move over a given time horizon.

### 1-Standard-Deviation Expected Move
```
Expected Move (1σ) = Price × IV × √(DTE/365)
```

Example: Stock at $100, IV = 30%, 21 DTE
```
Expected Move = $100 × 0.30 × √(21/365) = $100 × 0.30 × 0.2397 ≈ $7.19
```
The market is pricing a ±$7.19 (1σ) move over 21 days.
- 68% probability the stock stays within ±$7.19
- 32% probability of a move larger than ±$7.19

### What This Means for Strike Selection

The expected move anchors the strike decision:
- **ATM (0 delta OTM)**: requires any move at all to close ITM
- **1σ OTM strike**: requires a ~1 standard deviation move — about 16% probability
- **0.5σ OTM**: requires a half-standard-deviation move — about 30% probability

The bot targets delta = 0.35 ± 0.15. A 0.35 delta call is sitting roughly
0.4σ OTM — it requires a meaningful but not extreme move to become profitable.
This is a deliberate tradeoff between leverage (OTM) and cost (ATM).

---

## IV Skew

The vol surface is not flat. Different strikes and expirations carry different
IVs, and the shape of that surface contains information.

### Put Skew (Most Common in Equities)
Out-of-the-money puts typically have higher IV than OTM calls at the same
distance from spot. This reflects:
1. Demand for downside protection (portfolio hedgers buying puts)
2. Skewness in the actual return distribution (markets crash faster than they rise)
3. Supply/demand imbalance in the options market

**Practical read:** High put skew means puts are expensive. Buying OTM puts
in a high-skew environment means paying up. The bot's higher IV threshold for
puts (90 vs. 75 for calls) partially accounts for this structural richness.

### IV Skew as a Signal
The options signals agent computes IV skew as the difference between OTM put IV
and OTM call IV. A strong positive skew (>0.03) combined with a high P/C ratio
is a capitulation signal — institutions are paying up for downside protection,
which can be contrarian bullish.

### Term Structure
IV across expirations forms a curve:
- **Contango** (normal state): near-term IV < longer-dated IV
  → No immediate event risk; vol sellers favor near-term premium
- **Backwardation**: near-term IV > longer-dated IV
  → Near-term event risk priced in (earnings, binary event)
  → Be cautious buying near-term options — you're buying the event premium

---

## The IV Cycle: When to Buy and When to Sell

Understanding where you are in the IV cycle is as important as understanding
the directional thesis.

### The IV Compression / Expansion Pattern

| Market Condition | IV Behavior | Options Implication |
|---|---|---|
| Pre-event (earnings, FOMC) | IV expands as event approaches | Long options become expensive |
| Post-event | IV collapses sharply (IV crush) | Long options lose value even if move is favorable |
| Low-vol trending market | IV slowly compresses | Good time to buy options (cheap) |
| Market stress / selloff | IV spikes rapidly | Puts become expensive; buying calls can be contrarian |
| Post-spike recovery | IV slowly mean-reverts | Premium selling window opens |

**The IV Crush Problem:**
If you buy a call before earnings with IV rank = 65, and after the good earnings
report IV rank drops to 20, you need a large directional move just to overcome
the vega loss. Always check: "Am I buying into an event where IV will crush?"

The sentiment agent's keyword scan is designed to flag exactly this scenario —
binary events (earnings, FDA, M&A) are identified and can block the trade before
IV-infected premium is purchased.

---

## Worked Example: Reading a Full IV Setup

**Ticker:** XYZ at $150
**Current IV:** 28%
**20-day HV:** 19%
**IV/HV ratio:** 1.47
**IV Rank (bot formula):** (1.47 - 0.6) / 1.9 × 100 ≈ **46**
**DTE target:** 14 days
**Expected move (1σ):** $150 × 0.28 × √(14/365) ≈ **$8.20**

**Read:**
- IV rank of 46 — below the 75 call gate. Calls are permitted.
- IV/HV of 1.47 — options are moderately expensive (fair value is 1.0–1.3).
  Not a cheap entry, but within the tradeable zone.
- With a $8.20 expected move, a strike 5% OTM ($157.50) is sitting at roughly
  0.6σ OTM — the market assigns about 27% probability of expiring in the money.
- At target delta 0.35, the bot would select a strike closer to $153–$155.
- Break-even on a 0.35 delta call priced at $2.50: $155 + $2.50 = **$157.50**.
  The underlying needs to reach $157.50 for the trade to be profitable at expiry.
  That's a 5% move — within the 1σ range but not trivial.

**Decision input:** Moderately rich vol, reasonable break-even, setup depends on
directional conviction from technical + order flow agents to justify the entry.

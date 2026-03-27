# Greeks Intuition — Practical Reference

Greeks aren't formulas to memorize. They're the *language options use to
describe their own risk*. This reference translates each one into the kind of
intuition that matters when you're staring at a position.

---

## Delta (Δ) — The Directional Lever

**What it is:** How much the option price moves per $1 move in the underlying.
A delta of 0.40 means the option gains ~$0.40 if the stock rises $1.

**Intuition:**
- Delta is also a rough proxy for the probability of expiring in-the-money.
  A 0.35 delta call has roughly a 35% chance of finishing ITM at expiry.
- ATM options sit near 0.50 delta — a coin flip on direction at expiry.
- As the underlying moves in your favor, delta increases (calls) or decreases
  (puts) — the position self-reinforces. This is gamma working for you.
- Deep ITM options approach delta 1.0 — they behave almost like owning the stock.

**For the bot:** Target delta is 0.35 ± 0.15. This is the sweet spot between
directional leverage and premium cost. A 0.35 delta call needs the stock to move
roughly the premium amount above the strike to break even — that's the first
reality check on any setup.

**What to watch:**
- Delta exposure changes. A 0.35 delta call at entry might be 0.60 delta after a
  big move — you now own more directional risk than you originally sized for.
- Delta-adjusted notional = delta × contracts × 100 × underlying price. This is
  the real economic exposure of the position.

---

## Gamma (Γ) — The Acceleration of Delta

**What it is:** How fast delta changes per $1 move in the underlying.
High gamma means the position accelerates (or decelerates) quickly.

**Intuition:**
- Gamma is highest for near-the-money options close to expiration.
- Long options have positive gamma: as the underlying moves in your favor, you
  gain delta faster than you lose it on moves against you. This is convexity.
- Short options have negative gamma: adverse moves accelerate losses. This is the
  risk that makes short gamma dangerous in fast markets.
- Think of gamma as the "urgency" in a position. Low DTE + ATM = very high gamma.

**For the bot:** The 5–30 DTE window captures meaningful gamma without the
extreme decay curve of <5 DTE options. Positions held into the last few days
before expiry see gamma become dominant — the bot's DTE-tightening in risk
management (`{1:-20%, 2:-25%, 3:-30%, 5:-35%}`) is a direct response to this.

**What to watch:**
- Gamma risk is highest going into weekends and expiries — a gap open can cause
  large, instantaneous delta changes.
- For short option positions (not used by this bot, but relevant to analysis),
  negative gamma means losses can compound quickly in a fast market.

---

## Theta (Θ) — The Cost of Time

**What it is:** How much the option loses per day purely from time passing,
all else equal. Theta is usually expressed as a negative number for long options.

**Intuition:**
- Theta is the price you pay for convexity. Long options bleed every day.
  Short options collect that bleed — but take on delta/gamma risk in exchange.
- Theta decay is not linear. It accelerates as expiry approaches, especially
  in the last 30 days for OTM options. The decay curve is roughly the square
  root of time — theta at 30 DTE is roughly √2× faster than at 60 DTE.
- ATM options lose the most in absolute terms. Deep OTM options have little
  intrinsic value left to lose, but they can go to zero faster proportionally.

**For the bot:** The 7–21 DTE sweet spot in the contract quality score reflects
this — enough time for the thesis to play out, not so much DTE that you're
overpaying for time you don't need. A position at 5 DTE is fighting theta
hard; that's when the risk manager tightens stops automatically.

**What to watch:**
- If the underlying doesn't move, theta is your enemy. A stagnant stock bleeds
  long option premium every session. The breakeven trigger (currently adaptive
  from `risk_params.json`) exists partly to lock in gains before theta reverses them.
- Weekend decay: markets are closed but theta doesn't stop. Friday close to
  Monday open, you've lost ~3 days of theta on some options.

---

## Vega (ν) — The IV Exposure

**What it is:** How much the option price changes per 1 percentage point change
in implied volatility. A vega of 0.15 means the option gains $0.15 if IV rises 1%.

**Intuition:**
- Long options have positive vega: you want IV to rise (or stay high) after you buy.
- Short options have negative vega: you want IV to fall (IV crush) after you sell.
- Vega is largest for ATM options and longer-dated options. The further OTM or
  the closer to expiry, the less vega sensitivity.
- "IV crush" is the vega-driven repricing that happens after an anticipated event
  (earnings, FDA, FOMC) passes. Even if the underlying moves in your favor, a
  large drop in IV can more than offset the delta gain on a long option.

**For the bot:** The IV rank gate (calls >75, puts >90 blocked) is a direct vega
management tool. Buying when IV rank is high means buying expensive vega —
the probability of IV mean-reverting against you is elevated. When the bot does
enter a trade, IV rank below the threshold means vega is a tailwind, not a headwind.

**What to watch:**
- The IV/HV ratio is the cleanest single view on whether you're buying cheap or
  expensive vega. Below 1.0 = cheap relative to realized vol. Above 1.3 = rich.
- Vega sensitivity increases into events. Options bought pre-earnings often have
  inflated IV — the vega you're buying is priced at event-IV, not post-event-IV.

---

## Rho (ρ) — Interest Rate Sensitivity

**What it is:** How much the option price changes per 1% change in risk-free rates.

**Intuition:**
- Calls increase in value with rising rates (carrying stock costs more, so the
  right to buy it is worth more). Puts decrease.
- Rho matters most for long-dated options (LEAPS). For the 5–30 DTE range the
  bot trades, rho is a background variable — noticeable in rising-rate
  environments but rarely the deciding factor in a position.

**For the bot:** Practically irrelevant for the DTE range targeted. Worth noting
in rate-sensitive environments (rapid Fed moves) but not a primary input.

---

## The Greeks Together: A Position Read

When looking at any open position, the relevant read is:

1. **Am I delta-positive or delta-negative?** Does that match my thesis?
2. **What is my gamma telling me?** Am I approaching a high-gamma zone (near ATM,
   near expiry) where the position will move faster than expected?
3. **How fast is theta bleeding?** At the current DTE, is time working for or
   against me, and does the underlying need to move before theta becomes decisive?
4. **Is vega helping or hurting?** If IV has risen since entry, that's a tailwind
   on a long. If it's fallen, it's a headwind the underlying move needs to overcome.

A well-structured position has the Greeks working together: positive delta in the
right direction, positive gamma providing convexity, theta manageable within the
trade's expected duration, and vega aligned with the IV outlook at entry.

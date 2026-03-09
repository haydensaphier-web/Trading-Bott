"""
Technical Analysis Agent
========================
Fully deterministic — no LLM calls. Computes a bull/bear/neutral signal
from classical technical indicators applied to daily OHLCV data.

Indicators computed:
  RSI(14), MACD(12/26/9), Bollinger Bands(20,2), EMA(20/50/200),
  VWAP(rolling 20d), ATR(14), Relative Volume(20d avg),
  Support/Resistance (weekly/monthly), Double/Triple Bottom patterns

Volume is a critical confirmation layer — a breakout without volume is noise.
Volume surge (>1.5x average) in the direction of the trend significantly
increases signal conviction. This is the #1 false-breakout filter.
"""

from typing import Literal
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from utils.logger import get_logger

logger = get_logger(__name__)


class TechnicalSignal(BaseModel):
    ticker: str
    direction: Literal["bull", "bear", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0)
    indicators: dict


# ── Indicator functions ────────────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty else 50.0


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[float, float, float]:
    ema_fast    = close.ewm(span=fast, adjust=False).mean()
    ema_slow    = close.ewm(span=slow, adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram   = macd_line - signal_line
    return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(histogram.iloc[-1])


def _bbands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> tuple[float, float, float]:
    mid   = close.rolling(period).mean()
    std   = close.rolling(period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])


def _ema(close: pd.Series, period: int) -> float:
    return float(close.ewm(span=period, adjust=False).mean().iloc[-1])


def _vwap(df: pd.DataFrame, period: int = 20) -> float:
    """Rolling VWAP over `period` days using typical price × volume."""
    recent  = df.tail(period)
    typical = (recent["high"] + recent["low"] + recent["close"]) / 3
    return float((typical * recent["volume"]).sum() / recent["volume"].sum())


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    """Average True Range — measures volatility, not direction."""
    high  = df["high"]
    low   = df["low"]
    close = df["close"]
    tr    = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def _relative_volume(df: pd.DataFrame, period: int = 20) -> float:
    """
    Current day volume / 20-day average volume.
    >1.5 = elevated (moderate confirmation)
    >2.0 = surge (strong confirmation)
    <0.5 = drying up (reduced conviction)
    """
    avg_vol     = float(df["volume"].tail(period).mean())
    current_vol = float(df["volume"].iloc[-1])
    return round(current_vol / avg_vol, 2) if avg_vol > 0 else 1.0


def _support_resistance_levels(df: pd.DataFrame) -> dict:
    """
    Weekly (last 5 bars) and monthly (last 21 bars) S/R from OHLCV.
    Low = support, High = resistance.
    """
    weekly  = df.tail(5)
    monthly = df.tail(21)
    return {
        "weekly_support":    round(float(weekly["low"].min()), 2),
        "weekly_resistance": round(float(weekly["high"].max()), 2),
        "monthly_support":   round(float(monthly["low"].min()), 2),
        "monthly_resistance":round(float(monthly["high"].max()), 2),
    }


def _detect_bottom_pattern(
    df: pd.DataFrame,
    lookback: int = 40,
    tolerance: float = 0.03,
    min_recovery: float = 0.03,
) -> dict:
    """
    Detect double or triple bottom reversal patterns.

    Algorithm:
    1. Find local minima (bar lower than 2 bars on each side).
    2. Check if 2-3 minima cluster within `tolerance` of each other.
    3. Confirm meaningful recovery (≥ min_recovery %) between each pair.
    4. Return pattern name, support level, and neckline (resistance to break).

    Confirmation status:
      Confirmed = current price has closed ABOVE the neckline (breakout).
      Pending   = pattern exists but price still below neckline.
    """
    recent = df.tail(lookback).reset_index(drop=True)
    lows   = recent["low"].values

    local_mins: list[tuple[int, float]] = []
    for i in range(2, len(lows) - 2):
        if lows[i] < lows[i-1] and lows[i] < lows[i+1] \
                and lows[i] < lows[i-2] and lows[i] < lows[i+2]:
            local_mins.append((i, lows[i]))

    if len(local_mins) < 2:
        return {"pattern": "none", "level": None, "neckline": None}

    candidates = local_mins[-3:]

    def _clustered(mins: list) -> bool:
        prices = [m[1] for m in mins]
        avg    = sum(prices) / len(prices)
        return all(abs(p - avg) / avg <= tolerance for p in prices)

    def _has_recovery(mins: list) -> bool:
        for k in range(len(mins) - 1):
            i_start, p_start = mins[k]
            i_end, _         = mins[k + 1]
            segment_high     = recent["high"].iloc[i_start:i_end].max() if i_end > i_start else p_start
            if (segment_high - p_start) / p_start < min_recovery:
                return False
        return True

    if len(candidates) == 3 and _clustered(candidates) and _has_recovery(candidates):
        level    = round(float(np.mean([m[1] for m in candidates])), 2)
        neckline = round(float(recent["high"].iloc[candidates[0][0]:candidates[-1][0]].max()), 2)
        return {"pattern": "triple_bottom", "level": level, "neckline": neckline}

    pair = candidates[-2:]
    if _clustered(pair) and _has_recovery(pair):
        level    = round(float(np.mean([m[1] for m in pair])), 2)
        neckline = round(float(recent["high"].iloc[pair[0][0]:pair[-1][0]].max()), 2)
        return {"pattern": "double_bottom", "level": level, "neckline": neckline}

    return {"pattern": "none", "level": None, "neckline": None}


# ── Swing detection helpers ───────────────────────────────────────────────────

def _find_swing_lows(series, margin=2):
    lows = []
    for i in range(margin, len(series) - margin):
        if all(series[i] < series[i-j] and series[i] < series[i+j] for j in range(1, margin+1)):
            lows.append(i)
    return lows


def _find_swing_highs(series, margin=2):
    highs = []
    for i in range(margin, len(series) - margin):
        if all(series[i] > series[i-j] and series[i] > series[i+j] for j in range(1, margin+1)):
            highs.append(i)
    return highs


# ── RSI Divergence ────────────────────────────────────────────────────────────

def _detect_rsi_divergence(close: pd.Series, period: int = 14) -> str:
    """
    Detect bullish or bearish RSI divergence over the last 20 bars.
    Bullish divergence: price makes lower low, RSI makes higher low.
    Bearish divergence: price makes higher high, RSI makes lower high.
    """
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))

    # Work with last 20 bars
    recent_close = close.iloc[-20:].values
    recent_rsi = rsi_series.iloc[-20:].values

    if len(recent_close) < 20 or np.any(np.isnan(recent_rsi)):
        return "none"

    # Check for bullish divergence (swing lows)
    price_lows = _find_swing_lows(recent_close, margin=2)
    rsi_lows = _find_swing_lows(recent_rsi, margin=2)
    if len(price_lows) >= 2 and len(rsi_lows) >= 2:
        # Compare last two swing lows
        pl1, pl2 = price_lows[-2], price_lows[-1]
        rl1, rl2 = rsi_lows[-2], rsi_lows[-1]
        if recent_close[pl2] < recent_close[pl1] and recent_rsi[rl2] > recent_rsi[rl1]:
            return "bullish_divergence"

    # Check for bearish divergence (swing highs)
    price_highs = _find_swing_highs(recent_close, margin=2)
    rsi_highs = _find_swing_highs(recent_rsi, margin=2)
    if len(price_highs) >= 2 and len(rsi_highs) >= 2:
        ph1, ph2 = price_highs[-2], price_highs[-1]
        rh1, rh2 = rsi_highs[-2], rsi_highs[-1]
        if recent_close[ph2] > recent_close[ph1] and recent_rsi[rh2] < recent_rsi[rh1]:
            return "bearish_divergence"

    return "none"


# ── MACD Divergence ───────────────────────────────────────────────────────────

def _detect_macd_divergence(close: pd.Series) -> str:
    """
    Detect bullish or bearish MACD histogram divergence over the last 20 bars.
    Same logic as RSI divergence but using MACD histogram series.
    """
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line

    recent_close = close.iloc[-20:].values
    recent_hist = histogram.iloc[-20:].values

    if len(recent_close) < 20 or np.any(np.isnan(recent_hist)):
        return "none"

    # Check for bullish divergence (swing lows)
    price_lows = _find_swing_lows(recent_close, margin=2)
    hist_lows = _find_swing_lows(recent_hist, margin=2)
    if len(price_lows) >= 2 and len(hist_lows) >= 2:
        pl1, pl2 = price_lows[-2], price_lows[-1]
        hl1, hl2 = hist_lows[-2], hist_lows[-1]
        if recent_close[pl2] < recent_close[pl1] and recent_hist[hl2] > recent_hist[hl1]:
            return "bullish_divergence"

    # Check for bearish divergence (swing highs)
    price_highs = _find_swing_highs(recent_close, margin=2)
    hist_highs = _find_swing_highs(recent_hist, margin=2)
    if len(price_highs) >= 2 and len(hist_highs) >= 2:
        ph1, ph2 = price_highs[-2], price_highs[-1]
        hh1, hh2 = hist_highs[-2], hist_highs[-1]
        if recent_close[ph2] > recent_close[ph1] and recent_hist[hh2] < recent_hist[hh1]:
            return "bearish_divergence"

    return "none"


# ── Head & Shoulders ──────────────────────────────────────────────────────────

def _detect_head_shoulders(df: pd.DataFrame, lookback: int = 40) -> str:
    """
    Detect head & shoulders or inverse head & shoulders patterns.
    H&S: 3 peaks, middle is highest, shoulders within 3% tolerance.
    Inverse: 3 troughs, middle is lowest, shoulders within 3% tolerance.
    """
    recent = df.tail(lookback)
    highs = recent["high"].values
    lows = recent["low"].values
    tolerance = 0.03

    # Check for head & shoulders (3 peaks, middle highest)
    peaks = _find_swing_highs(highs, margin=2)
    if len(peaks) >= 3:
        # Take last 3 peaks
        p1, p2, p3 = peaks[-3], peaks[-2], peaks[-1]
        left_shoulder = highs[p1]
        head = highs[p2]
        right_shoulder = highs[p3]
        if head > left_shoulder and head > right_shoulder:
            # Check shoulders within tolerance of each other
            shoulder_avg = (left_shoulder + right_shoulder) / 2
            if abs(left_shoulder - right_shoulder) / shoulder_avg <= tolerance:
                return "head_and_shoulders"

    # Check for inverse head & shoulders (3 troughs, middle lowest)
    troughs = _find_swing_lows(lows, margin=2)
    if len(troughs) >= 3:
        t1, t2, t3 = troughs[-3], troughs[-2], troughs[-1]
        left_shoulder = lows[t1]
        head = lows[t2]
        right_shoulder = lows[t3]
        if head < left_shoulder and head < right_shoulder:
            shoulder_avg = (left_shoulder + right_shoulder) / 2
            if abs(left_shoulder - right_shoulder) / shoulder_avg <= tolerance:
                return "inverse_head_and_shoulders"

    return "none"


# ── Volatility Regime ─────────────────────────────────────────────────────────

def _volatility_regime(df: pd.DataFrame) -> str:
    """
    Classify current volatility regime by comparing 14-day ATR% to 60-day avg ATR%.
    Returns: 'low_vol', 'normal', 'high_vol', or 'extreme'.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    # ATR% = ATR / close * 100
    atr_pct = (tr / close) * 100
    atr_14 = float(atr_pct.rolling(14).mean().iloc[-1])
    atr_60 = float(atr_pct.rolling(60).mean().iloc[-1])

    if np.isnan(atr_14) or np.isnan(atr_60) or atr_60 == 0:
        return "normal"

    ratio = atr_14 / atr_60
    if ratio < 0.7:
        return "low_vol"
    elif ratio <= 1.3:
        return "normal"
    elif ratio <= 2.0:
        return "high_vol"
    else:
        return "extreme"


# ── Agent ──────────────────────────────────────────────────────────────────────

class TechnicalAgent:
    def run(self, ticker: str, ohlcv: pd.DataFrame) -> TechnicalSignal:
        close   = ohlcv["close"]
        current = float(close.iloc[-1])

        rsi                           = _rsi(close)
        macd_line, macd_sig, macd_hist = _macd(close)
        bb_upper, bb_mid, bb_lower    = _bbands(close)
        ema20                         = _ema(close, 20)
        ema50                         = _ema(close, 50)
        ema200                        = _ema(close, 200)
        vwap                          = _vwap(ohlcv)
        rv                            = _relative_volume(ohlcv)
        atr                           = _atr(ohlcv)
        bottom                        = _detect_bottom_pattern(ohlcv)
        levels                        = _support_resistance_levels(ohlcv)
        rsi_div                       = _detect_rsi_divergence(close)
        macd_div                      = _detect_macd_divergence(close)
        hs_pattern                    = _detect_head_shoulders(ohlcv)
        vol_regime                    = _volatility_regime(ohlcv)

        bull_score  = 0
        bear_score  = 0
        confluences: list[str] = []

        # ── RSI ───────────────────────────────────────────────────────────────
        if rsi < 30:
            bull_score += 2
            confluences.append(f"RSI oversold ({rsi:.1f})")
        elif rsi < 45:
            bull_score += 1
        elif rsi > 70:
            bear_score += 2
            confluences.append(f"RSI overbought ({rsi:.1f})")
        elif rsi > 55:
            bear_score += 1

        # ── MACD ─────────────────────────────────────────────────────────────
        if macd_hist > 0:
            bull_score += 1
            confluences.append("MACD histogram positive")
        elif macd_hist < 0:
            bear_score += 1
            confluences.append("MACD histogram negative")

        # ── Bollinger Bands ───────────────────────────────────────────────────
        bb_range = bb_upper - bb_lower
        if bb_range > 0:
            bb_pct = (current - bb_lower) / bb_range
            if bb_pct < 0.2:
                bull_score += 1
                confluences.append("Price near lower Bollinger Band")
            elif bb_pct > 0.8:
                bear_score += 1
                confluences.append("Price near upper Bollinger Band")

        # ── EMA trend stack ───────────────────────────────────────────────────
        if current > ema20 > ema50 > ema200:
            bull_score += 2
            confluences.append("Price above EMA20 > EMA50 > EMA200 (strong uptrend)")
        elif current < ema20 < ema50 < ema200:
            bear_score += 2
            confluences.append("Price below EMA20 < EMA50 < EMA200 (strong downtrend)")
        elif current > ema50:
            bull_score += 1
            confluences.append("Price above EMA50")
        elif current < ema50:
            bear_score += 1
            confluences.append("Price below EMA50")

        # ── VWAP ──────────────────────────────────────────────────────────────
        if current > vwap:
            bull_score += 1
            confluences.append(f"Price above VWAP (${vwap:.2f})")
        else:
            bear_score += 1
            confluences.append(f"Price below VWAP (${vwap:.2f})")

        # ── Volume confirmation ───────────────────────────────────────────────
        # Volume surge in the direction of the move is the #1 false-breakout filter.
        # Only add points if volume confirms an existing directional lean.
        if rv >= 2.0:
            if bull_score > bear_score:
                bull_score += 2
                confluences.append(f"Strong volume surge ({rv:.1f}x avg) — confirms bull move")
            elif bear_score > bull_score:
                bear_score += 2
                confluences.append(f"Strong volume surge ({rv:.1f}x avg) — confirms bear move")
        elif rv >= 1.5:
            if bull_score > bear_score:
                bull_score += 1
                confluences.append(f"Elevated volume ({rv:.1f}x avg) — supports bull bias")
            elif bear_score > bull_score:
                bear_score += 1
                confluences.append(f"Elevated volume ({rv:.1f}x avg) — supports bear bias")
        elif rv < 0.5:
            # Volume drying up — reduce conviction in the prevailing direction
            if bull_score > bear_score:
                bull_score = max(0, bull_score - 1)
                confluences.append(f"Low volume ({rv:.1f}x avg) — reduced bull conviction")
            elif bear_score > bull_score:
                bear_score = max(0, bear_score - 1)
                confluences.append(f"Low volume ({rv:.1f}x avg) — reduced bear conviction")

        # ── Weekly / Monthly support proximity ───────────────────────────────
        w_sup    = levels["weekly_support"]
        w_res    = levels["weekly_resistance"]
        m_sup    = levels["monthly_support"]
        m_res    = levels["monthly_resistance"]
        prox_pct = 0.015  # within 1.5% counts as "at level"

        if abs(current - w_sup) / w_sup <= prox_pct:
            bull_score += 1
            confluences.append(f"Price at weekly support (${w_sup})")
        if abs(current - m_sup) / m_sup <= prox_pct:
            bull_score += 2
            confluences.append(f"Price at monthly support (${m_sup}) — strong level")
        if abs(current - w_res) / w_res <= prox_pct:
            bear_score += 1
            confluences.append(f"Price at weekly resistance (${w_res})")
        if abs(current - m_res) / m_res <= prox_pct:
            bear_score += 2
            confluences.append(f"Price at monthly resistance (${m_res}) — strong level")

        # ── Double / Triple Bottom ────────────────────────────────────────────
        # Confirmed = price has closed above the neckline (valid breakout with support).
        # Pending   = pattern exists but neckline not yet broken — watch only, low weight.
        if bottom["pattern"] == "triple_bottom":
            neckline   = bottom["neckline"]
            level      = bottom["level"]
            above_neck = current > neckline if neckline else False
            if above_neck:
                bull_score += 4  # confirmed breakout — major structural signal
                confluences.append(f"TRIPLE BOTTOM CONFIRMED at ${level} | broke neckline ${neckline} ✓")
            else:
                bull_score += 1  # pending — minimal weight, potential only
                confluences.append(f"Triple bottom PENDING at ${level} | awaiting neckline ${neckline}")
        elif bottom["pattern"] == "double_bottom":
            neckline   = bottom["neckline"]
            level      = bottom["level"]
            above_neck = current > neckline if neckline else False
            if above_neck:
                bull_score += 3  # confirmed breakout — strong reversal signal
                confluences.append(f"DOUBLE BOTTOM CONFIRMED at ${level} | broke neckline ${neckline} ✓")
            else:
                bull_score += 1  # pending — minimal weight
                confluences.append(f"Double bottom PENDING at ${level} | awaiting neckline ${neckline}")

        # ── RSI Divergence ───────────────────────────────────────────────────
        if rsi_div == "bullish_divergence":
            bull_score += 2
            confluences.append("RSI bullish divergence (price lower low, RSI higher low)")
        elif rsi_div == "bearish_divergence":
            bear_score += 2
            confluences.append("RSI bearish divergence (price higher high, RSI lower high)")

        # ── MACD Divergence ──────────────────────────────────────────────────
        if macd_div == "bullish_divergence":
            bull_score += 1
            confluences.append("MACD bullish divergence")
        elif macd_div == "bearish_divergence":
            bear_score += 1
            confluences.append("MACD bearish divergence")

        # ── Head & Shoulders ─────────────────────────────────────────────────
        if hs_pattern == "head_and_shoulders":
            bear_score += 3
            confluences.append("Head & Shoulders pattern detected — bearish reversal")
        elif hs_pattern == "inverse_head_and_shoulders":
            bull_score += 3
            confluences.append("Inverse Head & Shoulders pattern detected — bullish reversal")

        # ── Direction & confidence ────────────────────────────────────────────
        total = bull_score + bear_score
        if total == 0:
            direction, confidence = "neutral", 0.5
        elif bull_score > bear_score:
            direction  = "bull"
            confidence = round(min(bull_score / (total + 2), 0.95), 2)
        elif bear_score > bull_score:
            direction  = "bear"
            confidence = round(min(bear_score / (total + 2), 0.95), 2)
        else:
            direction, confidence = "neutral", 0.5

        # ── Volatility regime confidence adjustment ──────────────────────────
        if vol_regime == "high_vol":
            confidence = round(confidence * 0.9, 2)
            confluences.append("High volatility regime — confidence reduced 10%")
        elif vol_regime == "extreme":
            confidence = round(confidence * 0.8, 2)
            confluences.append("Extreme volatility regime — confidence reduced 20%")

        atr_pct = round((atr / current) * 100, 2) if current > 0 else 0.0

        indicators = {
            "rsi":              round(rsi, 2),
            "macd_line":        round(macd_line, 4),
            "macd_signal":      round(macd_sig, 4),
            "macd_histogram":   round(macd_hist, 4),
            "bb_upper":         round(bb_upper, 2),
            "bb_lower":         round(bb_lower, 2),
            "bb_mid":           round(bb_mid, 2),
            "ema20":            round(ema20, 2),
            "ema50":            round(ema50, 2),
            "ema200":           round(ema200, 2),
            "vwap":             round(vwap, 2),
            "above_vwap":       current > vwap,
            "rv":               rv,
            "atr":              round(atr, 2),
            "atr_pct":          atr_pct,
            "bottom_pattern":   bottom["pattern"],
            "bottom_level":     bottom["level"],
            "bottom_neckline":  bottom["neckline"],
            "pattern_confirmed": (
                bottom["pattern"] != "none"
                and bottom["neckline"] is not None
                and current > bottom["neckline"]
            ),
            "rsi_divergence":       rsi_div,
            "macd_divergence":      macd_div,
            "hs_pattern":           hs_pattern,
            "vol_regime":           vol_regime,
            "ema200_trend":         "bull" if current > ema200 else "bear",
            "weekly_support":       levels["weekly_support"],
            "weekly_resistance":    levels["weekly_resistance"],
            "monthly_support":      levels["monthly_support"],
            "monthly_resistance":   levels["monthly_resistance"],
            "confluences":          confluences,
            "bull_score":           bull_score,
            "bear_score":           bear_score,
            "close":                round(current, 2),
        }

        logger.info(
            f"[TechnicalAgent] {ticker}: {direction} ({confidence:.2f}) | "
            f"RSI={rsi:.1f} | VWAP={'above' if current > vwap else 'below'} | "
            f"vol={rv:.1f}x | pattern={bottom['pattern']} | confluences={len(confluences)}"
        )
        return TechnicalSignal(
            ticker=ticker,
            direction=direction,
            confidence=confidence,
            indicators=indicators,
        )

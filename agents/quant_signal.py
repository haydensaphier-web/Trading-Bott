"""
Quant Signal Agent
==================
Pure deterministic signal engine. Replaces TechnicalAgent, OptionsSignalsAgent,
SentimentAgent, LLMAnalysisAgent, and ScoringAgent.

Three gates — ALL must pass for a trade to execute:
  Gate A: Volatility Edge  — IV/RV ratio < threshold (buying cheap vol)
  Gate B: Trend Strength   — ADX > threshold + EMA alignment + DI direction
  Gate C: Momentum         — 5d ROC directionally correct + volume confirmation

No LLM calls. No scoring. No conviction scale.
Binary: all gates pass → execute. Any gate fails → skip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from data.market_data import yang_zhang_rv
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class QuantSignal:
    ticker: str
    direction: str           # "buy_call" | "buy_put" | "skip"
    skip_reason: str         # "" if direction != "skip"

    # Gate results
    volatility_gate: bool = False
    trend_gate: bool = False
    momentum_gate: bool = False

    # ── Volatility parameters (Gate A) ────────────────────────────────────────
    iv_rv_ratio: Optional[float] = None   # IV / Yang-Zhang RV; gate passes if < threshold
    iv_rank: Optional[float] = None       # 0–100
    iv: Optional[float] = None            # raw ATM IV
    rv: Optional[float] = None            # Yang-Zhang 20-day RV (annualized)

    # ── Trend parameters (Gate B) ─────────────────────────────────────────────
    adx: Optional[float] = None
    di_plus: Optional[float] = None
    di_minus: Optional[float] = None
    ema20: Optional[float] = None
    ema50: Optional[float] = None
    ema200: Optional[float] = None
    price: Optional[float] = None
    price_vs_ema200_pct: Optional[float] = None  # (price - EMA200) / EMA200 * 100
    atr: Optional[float] = None
    atr_pct: Optional[float] = None              # ATR / price * 100

    # ── Momentum parameters (Gate C) ─────────────────────────────────────────
    roc_5d: Optional[float] = None     # (close[-1]/close[-6] - 1) * 100
    roc_10d: Optional[float] = None    # (close[-1]/close[-11] - 1) * 100
    volume_ratio: Optional[float] = None   # current vol / 20-day avg (look-ahead safe)

    # ── Bollinger ─────────────────────────────────────────────────────────────
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_pct: Optional[float] = None   # (price - lower) / (upper - lower)

    # ── Thresholds used (dynamic — from risk_params at call time) ─────────────
    iv_rv_threshold: float = 1.20
    adx_threshold: float = 25.0
    roc_threshold: float = 0.0
    volume_threshold: float = 0.8

    # ── Context ───────────────────────────────────────────────────────────────
    sector: Optional[str] = None
    spy_trend: str = "unknown"    # "bull" | "bear" | "unknown"
    regime: str = "normal"        # "normal" | "elevated" | "crisis"
    scan_time: str = ""

    # ── Signal Stack Score (Gate D) ───────────────────────────────────────────
    # Composite score from confirming factors. Computed only when Gates A-C pass.
    # Each factor below contributes points; trade requires min_signal_score to execute.
    signal_score: int = 0
    signal_score_gate: bool = False
    min_signal_score: int = 4       # from risk_params["min_signal_score"]

    # Trend quality
    adx_rising: bool = False        # ADX slope positive over last 3 bars (+1 pt)
    adx_slope: Optional[float] = None
    ema_stack_aligned: bool = False  # EMA20>EMA50 for calls / EMA20<EMA50 for puts (+1 pt)
    macd_accelerating: bool = False  # histogram growing in correct direction (+1 pt)
    macd_histogram: Optional[float] = None

    # Breakout / squeeze
    breakout_52w: bool = False       # new 52W high (calls) or low (puts) + volume (+3 pt)
    bb_squeeze_fired: bool = False   # BB squeeze firing in trade direction (+3 pt)
    rsi_divergence: bool = False     # RSI bullish/bearish divergence (+2 pt)

    # Options flow
    unusual_options_flow: bool = False   # vol/OI > 0.5 on correct side (+2 pt)
    options_vol_oi_ratio: Optional[float] = None
    pc_oi_ratio: Optional[float] = None  # put/call OI ratio
    pc_oi_squeeze: bool = False          # PC OI >1.5 for calls / <0.5 for puts (+2 pt)

    # External confirmation
    sector_etf_aligned: bool = False     # sector ETF trending with trade (+2 pt)
    sector_etf_roc_1d: Optional[float] = None
    sector_etf_roc_5d: Optional[float] = None
    rs_divergence: bool = False          # ticker outperforming/underperforming sector vs trade direction (+2 pt)
    rs_vs_sector: Optional[float] = None # composite RS score (positive=outperform, negative=underperform)
    orb_confirmed: bool = False          # Opening Range Breakout in trade direction (+2 pt)
    orb_high: Optional[float] = None
    orb_low: Optional[float] = None

    # Catalyst / timing
    days_to_earnings: Optional[int] = None
    earnings_blocked: bool = False       # hard skip: earnings ≤4 days (binary event risk)
    earnings_window: bool = False        # 8-14 days to earnings = IV expansion (+2 pt)
    # Market breadth context
    breadth_weak: bool = False           # distribution day — calls penalized (-1 pt)

    # Vol environment
    hv_pct_rank: Optional[float] = None  # current RV percentile vs 1Y (0=cheap,100=expensive)
    hv_low_rank: bool = False            # RV in bottom 30% = cheap vol vs own history (+2 pt)

    # Soft gate penalties (converted from hard blocks — for win-rate tracking)
    adx_penalty: bool = False      # ADX below threshold — -2 score penalty applied
    iv_rv_penalty: bool = False    # IV/RV above threshold — -2 score penalty applied
    ema200_penalty: bool = False   # Price violated EMA200 direction — -2 score penalty applied

    # PDF pricer outputs (set by orchestrator after PDFPricerAgent runs)
    pop: Optional[float] = None            # P(in-profit at expiry)
    ev_ratio: Optional[float] = None       # E[payoff] / premium_paid
    skew_ratio: Optional[float] = None     # left/right tail mass ratio
    pdf_edge_score: int = 0                # 0–4 pts contributed to Gate D
    pdf_valid: bool = False                # True when PDFPricerAgent returned valid result


# ── Indicator helpers ─────────────────────────────────────────────────────────

def _ema(series: pd.Series, period: int) -> float:
    """Exponential moving average — last value."""
    if len(series) < period:
        return float("nan")
    return float(series.ewm(span=period, adjust=False).mean().iloc[-1])


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    """Average True Range."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return float(tr.ewm(span=period, adjust=False).mean().iloc[-1])


def _bollinger(close: pd.Series, period: int = 20, std: float = 2.0) -> tuple[float, float, float]:
    """Returns (upper, mid, lower)."""
    if len(close) < period:
        return float("nan"), float("nan"), float("nan")
    mid = float(close.rolling(period).mean().iloc[-1])
    s = float(close.rolling(period).std(ddof=0).iloc[-1])
    return mid + std * s, mid, mid - std * s


def _compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Wilder's ADX, +DI, -DI.
    Returns (adx, di_plus, di_minus) or (None, None, None) if insufficient data.
    """
    if len(df) < period * 2 + 5:
        return None, None, None

    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    n = len(close)

    tr_arr = np.zeros(n)
    pdm_arr = np.zeros(n)
    mdm_arr = np.zeros(n)

    for i in range(1, n):
        tr_arr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdm_arr[i] = up if (up > dn and up > 0) else 0.0
        mdm_arr[i] = dn if (dn > up and dn > 0) else 0.0

    def _wilder_sum(arr: np.ndarray, p: int) -> np.ndarray:
        """Wilder smoothing with sum-based init — correct for TR/DM (absolute values)."""
        out = np.zeros(n)
        if n <= p:
            return out
        out[p] = arr[1 : p + 1].sum()
        for i in range(p + 1, n):
            out[i] = out[i - 1] - out[i - 1] / p + arr[i]
        return out

    def _wilder_mean(arr: np.ndarray, p: int, start: int) -> np.ndarray:
        """Wilder smoothing with mean-based init — correct for DX→ADX (normalized 0-100)."""
        out = np.zeros(n)
        if start >= n:
            return out
        out[start] = float(np.mean(arr[start - p + 1 : start + 1]))
        for i in range(start + 1, n):
            out[i] = (out[i - 1] * (p - 1) + arr[i]) / p
        return out

    atr_s = _wilder_sum(tr_arr, period)
    pdm_s = _wilder_sum(pdm_arr, period)
    mdm_s = _wilder_sum(mdm_arr, period)

    # Avoid divide-by-zero
    with np.errstate(divide="ignore", invalid="ignore"):
        dip = np.where(atr_s > 0, 100.0 * pdm_s / atr_s, 0.0)
        dim = np.where(atr_s > 0, 100.0 * mdm_s / atr_s, 0.0)
        dx = np.where(
            (dip + dim) > 0,
            100.0 * np.abs(dip - dim) / (dip + dim),
            0.0,
        )

    # ADX init = mean of first `period` DX values (DX is 0-100, sum-init inflates it)
    adx_start = period * 2
    adx_s = _wilder_mean(dx, period, adx_start)

    return float(adx_s[-1]), float(dip[-1]), float(dim[-1])


def _atm_iv(chain: pd.DataFrame, current_price: float, direction: str = "call") -> Optional[float]:
    """
    Extract ATM implied volatility from options chain.
    Looks at calls or puts within 3% of current price.
    Returns annualized IV (0–1 scale), or None if unavailable.
    """
    if chain is None or chain.empty:
        return None
    # Support both "type" and "option_type" column names
    type_col = next((c for c in chain.columns if c.lower() in ("type", "option_type")), None)
    if type_col is not None:
        side = chain[chain[type_col] == direction].copy()
    else:
        side = pd.DataFrame()
    if side.empty:
        # Fall back to the other side
        side = chain.copy()
    if "iv" not in side.columns:
        return None
    side = side.dropna(subset=["iv"])
    if side.empty:
        return None
    side["_dist"] = (side["strike"] - current_price).abs()
    # Take nearest 2 strikes by distance
    nearest = side.nsmallest(2, "_dist")
    iv_val = float(nearest["iv"].mean())
    return iv_val if iv_val > 0 else None


# ── Signal Stack helpers ──────────────────────────────────────────────────────

def _vix_term_structure_score_delta(
    direction: str, term_structure: str, vix9d_ratio: float
) -> int:
    """
    Gate D score modifier for VIX term structure.

    Backwardation (VIX > VIX3M): fear spike — buying call premium is expensive
    and the spike tends to mean-revert. Penalise call entries.
    Contango / unknown: neutral.

    Put entries during backwardation: do NOT penalise — fear spike is directionally
    aligned with a bearish position.
    """
    if term_structure == "backwardation" and direction == "buy_call":
        return -2
    return 0


def _rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI using Wilder's EMA smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def _macd_series(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    return macd, signal, macd - signal


def _bb_squeeze_fired(close: pd.Series, period: int = 20, lookback: int = 126) -> tuple[bool, str]:
    """
    BB squeeze: width contracts to multi-month min for several bars, then expands.
    Returns (fired, direction) where direction is 'up', 'down', or 'none'.
    """
    if len(close) < lookback + period:
        return False, "none"
    mid_s = close.rolling(period).mean()
    std_s = close.rolling(period).std(ddof=0)
    width_s = (4 * std_s) / mid_s.replace(0, float("nan"))
    width_min_s = width_s.rolling(lookback).min()
    in_squeeze = any(
        float(width_s.iloc[i]) <= float(width_min_s.iloc[i]) * 1.05
        for i in range(-8, -1)
        if abs(i) <= len(width_s) and not np.isnan(float(width_s.iloc[i]))
            and not np.isnan(float(width_min_s.iloc[i]))
    )
    now_expanding = (
        len(width_s.dropna()) >= 2
        and float(width_s.iloc[-1]) > float(width_s.iloc[-2])
    )
    if in_squeeze and now_expanding:
        d = "up" if float(close.iloc[-1]) > float(mid_s.iloc[-1]) else "down"
        return True, d
    return False, "none"


def _detect_52w_breakout(ohlcv: pd.DataFrame, direction: str, vol_ratio: Optional[float]) -> bool:
    """True if price breaks 52W high (calls) or low (puts) with volume >= 1.3x."""
    if len(ohlcv) < 50:
        return False
    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    lookback = min(252, len(ohlcv) - 1)
    current_close = float(close.iloc[-1])
    vol_ok = vol_ratio is not None and vol_ratio >= 1.3
    if direction == "buy_call":
        return current_close > float(high.iloc[-lookback:-1].max()) and vol_ok
    else:
        return current_close < float(low.iloc[-lookback:-1].min()) and vol_ok


def _detect_rsi_divergence(close: pd.Series, rsi: pd.Series, lookback: int = 20) -> tuple[bool, bool]:
    """
    Bullish div: price lower low + RSI higher low (reversal up).
    Bearish div: price higher high + RSI lower high (reversal down).
    Returns (bullish, bearish).
    """
    if len(close) < lookback + 5 or rsi.dropna().empty:
        return False, False
    half = lookback // 2
    p_r = close.iloc[-half:]
    p_p = close.iloc[-lookback:-half]
    r_r = rsi.iloc[-half:].dropna()
    r_p = rsi.iloc[-lookback:-half].dropna()
    if r_r.empty or r_p.empty:
        return False, False
    bullish = float(p_r.min()) < float(p_p.min()) and float(r_r.min()) > float(r_p.min())
    bearish = float(p_r.max()) > float(p_p.max()) and float(r_r.max()) < float(r_p.max())
    return bullish, bearish


def _detect_macd_accel(hist: pd.Series, direction: str) -> bool:
    """Histogram accelerating in trade direction — 3 consecutive bars growing."""
    h = hist.dropna()
    if len(h) < 3:
        return False
    h1, h2, h3 = float(h.iloc[-1]), float(h.iloc[-2]), float(h.iloc[-3])
    if direction == "buy_call":
        return h1 > 0 and h1 > h2 > h3
    else:
        return h1 < 0 and h1 < h2 < h3


def _detect_unusual_flow(chain: pd.DataFrame, direction: str) -> tuple[bool, float]:
    """Vol/OI > 0.5 on correct side = heavy fresh positioning (smart money)."""
    if chain is None or chain.empty:
        return False, 0.0
    cols = chain.columns.tolist()
    type_col = next((c for c in chain.columns if c.lower() in ("type", "option_type")), None)
    vol_col  = next((c for c in cols if "volume" in c.lower()), None)
    oi_col   = next((c for c in cols if "open_interest" in c.lower() or c.lower() == "oi"), None)
    if not all([type_col, vol_col, oi_col]):
        return False, 0.0
    side = "call" if direction == "buy_call" else "put"
    s = chain[chain[type_col] == side]
    if s.empty:
        return False, 0.0
    total_vol = float(s[vol_col].fillna(0).sum())
    total_oi  = float(s[oi_col].fillna(0).sum())
    if total_oi == 0:
        return False, 0.0
    ratio = round(total_vol / total_oi, 3)
    return ratio > 0.5, ratio


def _compute_pc_oi(chain: pd.DataFrame) -> Optional[float]:
    """Put/Call OI ratio. >1.5 = heavy short positioning = squeeze fuel for calls."""
    if chain is None or chain.empty:
        return None
    cols = chain.columns.tolist()
    type_col = next((c for c in chain.columns if c.lower() in ("type", "option_type")), None)
    oi_col   = next((c for c in cols if "open_interest" in c.lower() or c.lower() == "oi"), None)
    if not type_col or not oi_col:
        return None
    calls = float(chain[chain[type_col] == "call"][oi_col].fillna(0).sum())
    puts  = float(chain[chain[type_col] == "put"][oi_col].fillna(0).sum())
    return round(puts / calls, 3) if calls > 0 else None


def _detect_orb(
    intraday: Optional[pd.DataFrame],
    current: float,
    direction: str,
) -> tuple[bool, Optional[float], Optional[float]]:
    """
    Opening Range Breakout — first 30 min (9:30-10:00) high/low.
    Price above ORB high = bull confirmation; below ORB low = bear confirmation.
    """
    if intraday is None or intraday.empty or len(intraday) < 3:
        return False, None, None
    try:
        orb = intraday.between_time("09:30", "10:00")
    except Exception:
        return False, None, None
    if len(orb) < 2:
        return False, None, None
    orb_high = round(float(orb["high"].max()), 2)
    orb_low  = round(float(orb["low"].min()), 2)
    confirmed = (current > orb_high) if direction == "buy_call" else (current < orb_low)
    return confirmed, orb_high, orb_low


def _sector_aligned(
    etf_ohlcv: Optional[pd.DataFrame],
    direction: str,
) -> tuple[bool, Optional[float], Optional[float]]:
    """ETF 1d and 5d ROC both aligned with trade direction = institutional tailwind."""
    if etf_ohlcv is None or len(etf_ohlcv) < 6:
        return False, None, None
    close = etf_ohlcv["close"]
    roc_1d = round((float(close.iloc[-1]) / float(close.iloc[-2]) - 1) * 100, 3)
    roc_5d = round((float(close.iloc[-1]) / float(close.iloc[-6]) - 1) * 100, 3)
    if direction == "buy_call":
        aligned = roc_1d > 0 and roc_5d > 0
    else:
        aligned = roc_1d < 0 and roc_5d < 0
    return aligned, roc_1d, roc_5d


def _hv_pct_rank(ohlcv: pd.DataFrame, rv_current: Optional[float], lookback: int = 252) -> Optional[float]:
    """
    Where is today's RV vs its own 1-year history? (0=cheapest ever, 100=most expensive).
    <30 = buying options when vol is historically quiet = better edge buying premium.
    """
    if rv_current is None or len(ohlcv) < lookback:
        return None
    required = {"open", "high", "low", "close"}
    if not required.issubset(ohlcv.columns):
        return None
    yz = yang_zhang_rv(ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], window=20)
    hist = yz[yz > 0].iloc[-lookback:]
    if len(hist) < 20:
        return None
    return round(float((hist < rv_current).sum()) / len(hist) * 100, 1)


def _adx_slope(ohlcv: pd.DataFrame, period: int = 14) -> tuple[Optional[float], bool]:
    """ADX 3-bar slope — is the trend strengthening or weakening?"""
    if len(ohlcv) < period * 2 + 8:
        return None, False
    vals = []
    for cut in (len(ohlcv) - 2, len(ohlcv) - 1, len(ohlcv)):
        a, _, _ = _compute_adx(ohlcv.iloc[:cut], period)
        if a is not None:
            vals.append(a)
    if len(vals) < 2:
        return None, False
    slope = round(vals[-1] - vals[0], 2)
    return slope, slope > 0


# Sector → ETF lookup used by orchestrator to pre-fetch ETF data
SECTOR_ETF_MAP: dict[str, str] = {
    "Technology": "XLK",
    "Financials": "XLF",
    "Finance": "XLF",
    "Healthcare": "XLV",
    "Health Care": "XLV",
    "Energy": "XLE",
    "Consumer Discretionary": "XLY",
    "Consumer Cyclical": "XLY",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Consumer Staples": "XLP",
    "Consumer Defensive": "XLP",
    "Communication Services": "XLC",
    "Telecommunications": "XLC",
}

# Ticker → sector for common large-caps (fallback when sector not passed in)
TICKER_SECTOR_MAP: dict[str, str] = {
    # Tech
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Technology", "GOOG": "Technology", "META": "Technology",
    "AMZN": "Consumer Discretionary", "NFLX": "Communication Services",
    "AMD": "Technology", "INTC": "Technology", "QCOM": "Technology",
    "AVGO": "Technology", "TSM": "Technology", "ASML": "Technology",
    "CRM": "Technology", "ORCL": "Technology", "SAP": "Technology",
    "ADBE": "Technology", "NOW": "Technology", "SNOW": "Technology",
    "PLTR": "Technology", "UBER": "Technology", "LYFT": "Technology",
    # Financials
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "MS": "Financials", "C": "Financials", "WFC": "Financials",
    "BLK": "Financials", "AXP": "Financials", "V": "Financials",
    "MA": "Financials", "PYPL": "Financials", "SQ": "Financials",
    # Healthcare
    "JNJ": "Health Care", "UNH": "Health Care", "PFE": "Health Care",
    "ABBV": "Health Care", "MRK": "Health Care", "LLY": "Health Care",
    "TMO": "Health Care", "ABT": "Health Care", "AMGN": "Health Care",
    "GILD": "Health Care", "MRNA": "Health Care", "BIIB": "Health Care",
    # Energy
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "SLB": "Energy", "OXY": "Energy", "PSX": "Energy",
    # Consumer
    "TSLA": "Consumer Discretionary", "F": "Consumer Discretionary",
    "GM": "Consumer Discretionary", "NKE": "Consumer Discretionary",
    "HD": "Consumer Discretionary", "LOW": "Consumer Discretionary",
    "MCD": "Consumer Staples", "KO": "Consumer Staples",
    "PEP": "Consumer Staples", "WMT": "Consumer Staples",
    # Industrials / other
    "BA": "Industrials", "CAT": "Industrials", "DE": "Industrials",
    "GE": "Industrials", "HON": "Industrials", "RTX": "Industrials",
    "LMT": "Industrials", "NOC": "Industrials",
    # ETFs — no sector alignment needed
    "SPY": None, "QQQ": None, "IWM": None, "DIA": None,
    "XLK": None, "XLF": None, "XLV": None, "XLE": None,
}


# ── Agent ─────────────────────────────────────────────────────────────────────

class QuantSignalAgent:
    """
    Pure quant signal engine. All three gates must pass to produce a tradeable direction.

    Replaces: TechnicalAgent, OptionsSignalsAgent, SentimentAgent, LLMAnalysisAgent, ScoringAgent.
    """

    def run(
        self,
        ticker: str,
        ohlcv: pd.DataFrame,
        options_chain: pd.DataFrame,
        spy_trend: str = "unknown",
        regime: str = "normal",
        sector: Optional[str] = None,
        scan_time: str = "",
        risk_params: Optional[dict] = None,
        # ── Signal Stack extras (all optional — won't break callers) ──────────
        sector_etf_ohlcv: Optional[pd.DataFrame] = None,  # pre-fetched ETF bars
        intraday_bars: Optional[pd.DataFrame] = None,     # today's 5-min bars for ORB
        days_to_earnings: Optional[int] = None,           # days until next earnings
        breadth_weak: bool = False,                        # distribution day from regime
        regime_obj=None,                                   # C1: MarketRegime instance
        pdf_edge_score: int = 0,                           # bonus pts from PDFPricerAgent
    ) -> QuantSignal:
        """
        Run all three gates and return a QuantSignal.

        Parameters
        ----------
        ticker       : ticker symbol
        ohlcv        : daily OHLCV DataFrame (260 bars recommended for valid EMA200)
        options_chain: live options chain DataFrame from OptionsChainClient
        spy_trend    : "bull" | "bear" | "unknown" from MarketRegimeAgent
        regime       : "normal" | "elevated" | "crisis" from MarketRegimeAgent
        sector       : sector name from SectorSelectorAgent
        scan_time    : e.g. "09:45" — for logging and statistical analysis
        risk_params  : current risk_params.json dict (for dynamic thresholds)
        """
        rp = risk_params or {}

        # Load dynamic thresholds (fall back to config defaults)
        from config import config
        iv_rv_thr   = float(rp.get("iv_rv_threshold",  config.IV_RV_THRESHOLD))
        adx_thr     = float(rp.get("adx_threshold",    config.ADX_THRESHOLD))
        roc_thr     = float(rp.get("roc_threshold",    config.ROC_THRESHOLD))
        vol_thr     = float(rp.get("volume_threshold", config.VOLUME_THRESHOLD))

        if len(ohlcv) < 50:
            return QuantSignal(
                ticker=ticker, direction="skip",
                skip_reason=f"insufficient OHLCV data ({len(ohlcv)} bars)",
                spy_trend=spy_trend, regime=regime, sector=sector, scan_time=scan_time,
                iv_rv_threshold=iv_rv_thr, adx_threshold=adx_thr,
                roc_threshold=roc_thr, volume_threshold=vol_thr,
            )

        # ── Earnings hard block (pre-gates) ──────────────────────────────────
        # Earnings within 4 days = binary event risk: IV crush kills calls post-earnings,
        # and both directions face gap risk that overrides technicals.
        # Range 5-7: score -1 penalty applied in Gate D.
        # Range 8-14: +2 bonus (pre-earnings IV expansion play) — unchanged.
        if days_to_earnings is not None and 0 <= days_to_earnings <= 4:
            return QuantSignal(
                ticker=ticker, direction="skip",
                skip_reason=(
                    f"earnings in {days_to_earnings}d — binary event risk, "
                    f"IV crush likely post-announcement"
                ),
                days_to_earnings=days_to_earnings,
                earnings_blocked=True,
                spy_trend=spy_trend, regime=regime, sector=sector, scan_time=scan_time,
                iv_rv_threshold=iv_rv_thr, adx_threshold=adx_thr,
                roc_threshold=roc_thr, volume_threshold=vol_thr,
            )

        close   = ohlcv["close"]
        current = float(close.iloc[-1])

        # ── Compute all indicators ────────────────────────────────────────────
        ema20  = _ema(close, 20)
        ema50  = _ema(close, 50)
        ema200 = _ema(close, 200)
        atr_v  = _atr(ohlcv)
        atr_pct_v = round((atr_v / current) * 100, 2) if current > 0 else None
        bb_upper, bb_mid, bb_lower = _bollinger(close)
        bb_pct_v = (
            round((current - bb_lower) / (bb_upper - bb_lower), 4)
            if (bb_upper - bb_lower) > 0 else None
        )

        adx_v, dip_v, dim_v = _compute_adx(ohlcv)

        # ROC (look-ahead safe — using iloc[-1] vs iloc[-6])
        roc_5d_v = roc_10d_v = None
        if len(close) >= 11:
            roc_5d_v  = round((float(close.iloc[-1]) / float(close.iloc[-6])  - 1) * 100, 3)
            roc_10d_v = round((float(close.iloc[-1]) / float(close.iloc[-11]) - 1) * 100, 3)

        # Volume ratio — exclude current bar from baseline (look-ahead bias fix)
        # Time-normalize today's partial bar: the last OHLCV bar is today's incomplete
        # daily bar. At 12:15 PM only ~42% of the day has elapsed, so raw volume is
        # systematically underestimated vs the 20-day full-day average.
        vol_ratio_v = None
        if "volume" in ohlcv.columns and len(ohlcv) >= 22:
            avg_vol = float(ohlcv["volume"].iloc[-21:-1].mean())
            cur_vol = float(ohlcv["volume"].iloc[-1])
            # Scale partial-day volume to projected full-day (9:30–16:00 = 390 min)
            if scan_time and ":" in scan_time:
                try:
                    h, m = map(int, scan_time.split(":"))
                    elapsed_min = h * 60 + m - (9 * 60 + 30)
                    if 0 < elapsed_min < 390:
                        cur_vol = cur_vol * (390.0 / elapsed_min)
                except (ValueError, TypeError):
                    pass
            vol_ratio_v = round(cur_vol / avg_vol, 3) if avg_vol > 0 else None

        # Yang-Zhang RV
        rv_v = None
        required_cols = {"open", "high", "low", "close"}
        if required_cols.issubset(ohlcv.columns) and len(ohlcv) >= 22:
            yz = yang_zhang_rv(ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], window=20)
            rv_v = float(yz.iloc[-1]) if yz.iloc[-1] > 0 else None

        # ATM IV from chain
        iv_v = _atm_iv(options_chain, current, direction="call")
        if iv_v is None:
            iv_v = _atm_iv(options_chain, current, direction="put")

        # IV/RV ratio
        iv_rv_v = None
        if iv_v is not None and rv_v is not None and rv_v > 0:
            iv_rv_v = round(iv_v / rv_v, 4)

        # IV rank (from options chain if available)
        iv_rank_v = None
        if not (options_chain is None or options_chain.empty):
            if "iv_rank" in options_chain.columns:
                iv_rank_v = float(options_chain["iv_rank"].iloc[0]) if not options_chain["iv_rank"].isna().all() else None

        price_vs_ema200_v = None
        if not np.isnan(ema200) and ema200 > 0:
            price_vs_ema200_v = round((current - ema200) / ema200 * 100, 3)

        # ── Gate B: determine direction from ADX DI ───────────────────────────
        direction = "skip"
        skip_reason = ""
        trend_gate = False
        volatility_gate = False
        momentum_gate = False

        # Determine direction from DI — ADX below threshold is a soft penalty, not a hard block
        adx_below_threshold = False
        ema200_violated = False
        if adx_v is None or dip_v is None or dim_v is None:
            skip_reason = "ADX unavailable (insufficient data)"
        else:
            # Flag low ADX for scoring penalty (ranging market = weaker setup)
            if adx_v < adx_thr:
                adx_below_threshold = True
                logger.debug(
                    f"[QuantSignal] {ticker}: ADX={adx_v:.1f} < {adx_thr} "
                    f"(ranging — -2 score penalty)"
                )

            # Direction from DI
            if dip_v > dim_v:
                di_direction = "buy_call"
            elif dim_v > dip_v:
                di_direction = "buy_put"
            else:
                di_direction = "skip"
                skip_reason = "DI+ == DI- (no clear direction)"

            if di_direction != "skip":
                if np.isnan(ema200):
                    skip_reason = "EMA200 unavailable (need 200+ bars)"
                else:
                    # EMA200 is now a soft penalty instead of a hard block
                    if di_direction == "buy_call" and current < ema200:
                        ema200_violated = True
                        logger.debug(
                            f"[QuantSignal] {ticker}: CALL below EMA200 ${ema200:.2f} "
                            f"— -2 score penalty"
                        )
                    elif di_direction == "buy_put" and current > ema200:
                        ema200_violated = True
                        logger.debug(
                            f"[QuantSignal] {ticker}: PUT above EMA200 ${ema200:.2f} "
                            f"— -2 score penalty"
                        )
                    direction = di_direction
                    trend_gate = True

        # ── Gate A: Volatility Edge ───────────────────────────────────────────
        # Threshold ≥ 99 is a sentinel used by the backtester to bypass this
        # gate when no historical options chain is available.
        # IV/RV above threshold is now a soft penalty (-2 score) rather than a
        # hard block — expensive vol is a headwind, not a disqualifier.
        _vol_gate_bypassed = iv_rv_thr >= 99.0
        iv_rv_expensive = False
        if trend_gate:
            if _vol_gate_bypassed:
                volatility_gate = True   # bypass — backtester / no-IV mode
            elif iv_rv_v is None:
                # No IV data — allow through without penalty (can't verify)
                volatility_gate = True
            elif iv_rv_v >= iv_rv_thr:
                # Expensive vol — apply score penalty but don't block
                iv_rv_expensive = True
                volatility_gate = True
                logger.debug(
                    f"[QuantSignal] {ticker}: IV/RV={iv_rv_v:.2f} ≥ {iv_rv_thr} "
                    f"(expensive vol — -2 score penalty)"
                )
            else:
                volatility_gate = True

        # ── Gate C: Momentum ──────────────────────────────────────────────────
        if trend_gate and volatility_gate:
            if roc_5d_v is None or vol_ratio_v is None:
                momentum_gate = False
                skip_reason = "ROC/volume data unavailable"
                direction = "skip"
            else:
                # ROC must be in the correct direction
                roc_ok = (
                    (direction == "buy_call" and roc_5d_v > roc_thr) or
                    (direction == "buy_put"  and roc_5d_v < -roc_thr)
                )
                vol_ok = vol_ratio_v >= vol_thr
                if not roc_ok:
                    skip_reason = (
                        f"ROC5={roc_5d_v:+.2f}% wrong direction for {direction} "
                        f"(threshold ±{roc_thr:.1f}%)"
                    )
                    direction = "skip"
                elif not vol_ok:
                    skip_reason = (
                        f"Volume={vol_ratio_v:.2f}x < {vol_thr}x threshold (weak participation)"
                    )
                    direction = "skip"
                else:
                    momentum_gate = True

        # ── Gate D: Signal Stack Score ────────────────────────────────────────
        # Computed only when base gates pass. Requires min_signal_score to trade.
        min_score = int(rp.get("min_signal_score", 3))
        score = 0
        score_gate = False
        adx_slope_v, adx_rising_v = None, False
        ema_stack_v = False
        macd_accel_v = False
        macd_hist_v = None
        breakout_52w_v = False
        bb_squeeze_v = False
        rsi_div_v = False
        unusual_flow_v = False
        flow_ratio_v = None
        pc_oi_v = None
        pc_oi_squeeze_v = False
        sector_aligned_v = False
        etf_roc_1d_v = None
        etf_roc_5d_v = None
        rs_div_v = False
        rs_vs_sector_v: Optional[float] = None
        orb_v = False
        orb_high_v = None
        orb_low_v = None
        earnings_window_v = False
        hv_rank_v = None
        hv_low_v = False

        if momentum_gate:
            # ADX slope (+1) — trend strengthening, not topping
            adx_slope_v, adx_rising_v = _adx_slope(ohlcv)
            if adx_rising_v:
                score += 1

            # EMA stack (+1) — short trend aligned with medium trend
            ema_stack_v = (
                (direction == "buy_call" and not np.isnan(ema20) and not np.isnan(ema50) and ema20 > ema50) or
                (direction == "buy_put"  and not np.isnan(ema20) and not np.isnan(ema50) and ema20 < ema50)
            )
            if ema_stack_v:
                score += 1

            # MACD acceleration (+1) — histogram growing in trade direction
            _, _, hist_s = _macd_series(close)
            macd_accel_v = _detect_macd_accel(hist_s, direction)
            macd_hist_v = round(float(hist_s.iloc[-1]), 4) if not hist_s.empty else None
            if macd_accel_v:
                score += 1

            # RSI divergence (+2) — reversal precision signal
            rsi_s = _rsi_series(close)
            bull_div, bear_div = _detect_rsi_divergence(close, rsi_s)
            rsi_div_v = bull_div if direction == "buy_call" else bear_div
            if rsi_div_v:
                score += 2

            # 52W breakout (+3) — momentum continuation anomaly
            breakout_52w_v = _detect_52w_breakout(ohlcv, direction, vol_ratio_v)
            if breakout_52w_v:
                score += 3

            # BB squeeze firing (+3) — volatility expansion in trade direction
            sq_fired, sq_dir = _bb_squeeze_fired(close)
            bb_squeeze_v = (
                sq_fired and
                ((direction == "buy_call" and sq_dir == "up") or
                 (direction == "buy_put"  and sq_dir == "down"))
            )
            if bb_squeeze_v:
                score += 3

            # Unusual options flow (+2) — smart money positioning
            unusual_flow_v, flow_ratio_v = _detect_unusual_flow(options_chain, direction)
            if unusual_flow_v:
                score += 2

            # P/C OI squeeze setup (+2) — heavy short positioning = squeeze fuel
            pc_oi_v = _compute_pc_oi(options_chain)
            if pc_oi_v is not None:
                pc_oi_squeeze_v = (
                    (direction == "buy_call" and pc_oi_v > 1.5) or
                    (direction == "buy_put"  and pc_oi_v < 0.5)
                )
                if pc_oi_squeeze_v:
                    score += 2

            # Sector ETF alignment (+2) — institutional tailwind
            # Resolve ETF from passed-in ohlcv, or look up from sector/ticker map
            _etf_data = sector_etf_ohlcv
            if _etf_data is None and sector is not None:
                pass  # caller didn't pre-fetch; skip (no penalty)
            sector_aligned_v, etf_roc_1d_v, etf_roc_5d_v = _sector_aligned(_etf_data, direction)
            if sector_aligned_v:
                score += 2

            # RS divergence (+2) — ticker outperforming a bearish sector (calls) or
            # underperforming a bullish sector (puts) is a stronger setup than raw ETF alignment.
            # Composite RS: 0.6 * rs_5 + 0.4 * rs_20 (excess return vs sector ETF).
            if _etf_data is not None and len(_etf_data) >= 21 and len(ohlcv) >= 21:
                try:
                    tc = ohlcv["close"]
                    sc = _etf_data["close"]
                    rs_5  = (float(tc.iloc[-1]) / float(tc.iloc[-6])  - 1) - \
                            (float(sc.iloc[-1]) / float(sc.iloc[-6])  - 1)
                    rs_20 = (float(tc.iloc[-1]) / float(tc.iloc[-21]) - 1) - \
                            (float(sc.iloc[-1]) / float(sc.iloc[-21]) - 1)
                    rs_vs_sector_v = round(0.6 * rs_5 + 0.4 * rs_20, 4)
                    # Award RS divergence credit when ticker moves counter to its sector
                    # but in the direction of the trade — strongest divergence setups
                    RS_DIV_THRESHOLD = 0.02  # 2% excess return over sector
                    if direction == "buy_call" and rs_vs_sector_v >= RS_DIV_THRESHOLD:
                        rs_div_v = True
                        score += 2
                    elif direction == "buy_put" and rs_vs_sector_v <= -RS_DIV_THRESHOLD:
                        rs_div_v = True
                        score += 2
                except Exception:
                    pass

            # ORB confirmation (+2) — intraday direction confirmed
            orb_v, orb_high_v, orb_low_v = _detect_orb(intraday_bars, current, direction)
            if orb_v:
                score += 2

            # Earnings window (+2) — IV expansion catalyst in range
            if days_to_earnings is not None and 8 <= days_to_earnings <= 14:
                earnings_window_v = True
                score += 2

            # Near-earnings penalty (-1) — 5-7 days: too close for clean IV expansion
            # but not close enough to hard-block (events > min_dte may not be captured)
            if days_to_earnings is not None and 5 <= days_to_earnings <= 7 and direction == "buy_call":
                score -= 1

            # Breadth weak penalty (-1 for calls) — distribution day headwind
            # Puts are unaffected (weak breadth is confirming for bear direction)
            if breadth_weak and direction == "buy_call":
                score -= 1

            # SPY macro bear penalty (-2 for calls) — unfavorable macro regime
            if spy_trend == "bear" and direction == "buy_call":
                score -= 2

            # HV percentile rank (+2) — buying options when vol is historically cheap
            hv_rank_v = _hv_pct_rank(ohlcv, rv_v)
            hv_low_v = hv_rank_v is not None and hv_rank_v < 30
            if hv_low_v:
                score += 2

            # C1: VIX term structure penalty (flag-gated)
            if rp.get("feature_flags", {}).get("vix_term_structure_score", False):
                ts_delta = _vix_term_structure_score_delta(
                    direction=direction,
                    term_structure=getattr(regime_obj, "term_structure", "unknown"),
                    vix9d_ratio=getattr(regime_obj, "vix9d_ratio", 0.0),
                )
                score += ts_delta

            # Soft gate penalties (converted from hard blocks)
            if adx_below_threshold:
                score -= 2   # ranging market — weaker directional setup
            if ema200_violated:
                score -= 2   # counter-trend vs macro — weaker conviction
            if iv_rv_expensive:
                score -= 2   # expensive vol — reduced edge on premium

            # PDF edge: expected-value-derived bonus from PDFPricerAgent
            score += pdf_edge_score

            # Gate D: enforce min_signal_score — trades require confirming factors.
            score_gate = score >= min_score
            if not score_gate:
                skip_reason = f"Gate D: signal_score={score} < min_signal_score={min_score}"

        # ── Build signal ──────────────────────────────────────────────────────
        all_gates = trend_gate and volatility_gate and momentum_gate and score_gate
        if not all_gates and not skip_reason:
            skip_reason = "gates failed"

        sig = QuantSignal(
            ticker=ticker,
            direction=direction,
            skip_reason=skip_reason,
            volatility_gate=volatility_gate,
            trend_gate=trend_gate,
            momentum_gate=momentum_gate,
            # Volatility
            iv_rv_ratio=iv_rv_v,
            iv_rank=iv_rank_v,
            iv=round(iv_v, 4) if iv_v else None,
            rv=round(rv_v, 4) if rv_v else None,
            # Trend
            adx=round(adx_v, 2) if adx_v is not None else None,
            di_plus=round(dip_v, 2) if dip_v is not None else None,
            di_minus=round(dim_v, 2) if dim_v is not None else None,
            ema20=round(ema20, 2) if not np.isnan(ema20) else None,
            ema50=round(ema50, 2) if not np.isnan(ema50) else None,
            ema200=round(ema200, 2) if not np.isnan(ema200) else None,
            price=round(current, 2),
            price_vs_ema200_pct=price_vs_ema200_v,
            atr=round(atr_v, 3) if atr_v else None,
            atr_pct=atr_pct_v,
            # Momentum
            roc_5d=roc_5d_v,
            roc_10d=roc_10d_v,
            volume_ratio=vol_ratio_v,
            # Bollinger
            bb_upper=round(bb_upper, 2) if not np.isnan(bb_upper) else None,
            bb_lower=round(bb_lower, 2) if not np.isnan(bb_lower) else None,
            bb_pct=bb_pct_v,
            # Thresholds
            iv_rv_threshold=iv_rv_thr,
            adx_threshold=adx_thr,
            roc_threshold=roc_thr,
            volume_threshold=vol_thr,
            # Context
            sector=sector,
            spy_trend=spy_trend,
            regime=regime,
            scan_time=scan_time,
            # Signal Stack (Gate D)
            signal_score=score,
            signal_score_gate=score_gate,
            min_signal_score=int(rp.get("min_signal_score", 3)),
            adx_rising=adx_rising_v,
            adx_slope=adx_slope_v,
            ema_stack_aligned=ema_stack_v,
            macd_accelerating=macd_accel_v,
            macd_histogram=macd_hist_v,
            breakout_52w=breakout_52w_v,
            bb_squeeze_fired=bb_squeeze_v,
            rsi_divergence=rsi_div_v,
            unusual_options_flow=unusual_flow_v,
            options_vol_oi_ratio=flow_ratio_v,
            pc_oi_ratio=pc_oi_v,
            pc_oi_squeeze=pc_oi_squeeze_v,
            sector_etf_aligned=sector_aligned_v,
            sector_etf_roc_1d=etf_roc_1d_v,
            sector_etf_roc_5d=etf_roc_5d_v,
            rs_divergence=rs_div_v,
            rs_vs_sector=rs_vs_sector_v,
            orb_confirmed=orb_v,
            orb_high=orb_high_v,
            orb_low=orb_low_v,
            days_to_earnings=days_to_earnings,
            earnings_blocked=False,
            earnings_window=earnings_window_v,
            breadth_weak=breadth_weak,
            hv_pct_rank=hv_rank_v,
            hv_low_rank=hv_low_v,
            adx_penalty=adx_below_threshold,
            iv_rv_penalty=iv_rv_expensive,
            ema200_penalty=ema200_violated,
        )

        if all_gates:
            iv_str  = f"{iv_rv_v:.2f}" if iv_rv_v is not None else "n/a"
            roc_str = f"{roc_5d_v:+.2f}%" if roc_5d_v is not None else "n/a"
            vol_str = f"{vol_ratio_v:.2f}x" if vol_ratio_v is not None else "n/a"
            factors = [
                f for f, v in [
                    ("52W", breakout_52w_v), ("SQZ", bb_squeeze_v),
                    ("DIV", rsi_div_v),      ("MACD", macd_accel_v),
                    ("UOF", unusual_flow_v), ("ORB", orb_v),
                    ("ETF", sector_aligned_v), ("RS↑", rs_div_v), ("EARN", earnings_window_v),
                ] if v
            ]
            logger.info(
                f"[QuantSignal] {ticker}: {direction.upper()} ✓ score={score} "
                f"[{','.join(factors) or 'base'}] | "
                f"ADX={sig.adx:.1f} DI+={sig.di_plus:.1f} DI-={sig.di_minus:.1f} | "
                f"IV/RV={iv_str} | ROC5={roc_str} | Vol={vol_str}"
            )
        else:
            logger.debug(f"[QuantSignal] {ticker}: SKIP — {skip_reason}")

        return sig

"""Tests for edge parameter fixes P4 (ROC threshold) + P5 (IV/RV threshold) + P6 (R/R ratio)."""
import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestSignalGateThresholds:
    """P4 + P5: ROC and IV/RV gate thresholds must reflect tightened values."""

    def test_roc_threshold_config_default(self):
        """Config default ROC_THRESHOLD must be 1.5 (requires real momentum, not just direction)."""
        from config import config
        assert config.ROC_THRESHOLD == 1.5, (
            f"ROC_THRESHOLD should be 1.5 (requires +1.5% 5d move), got {config.ROC_THRESHOLD}"
        )

    def test_iv_rv_threshold_config_default(self):
        """Config default IV_RV_THRESHOLD must be 1.0 (options fairly/cheaply priced vs actual vol)."""
        from config import config
        assert config.IV_RV_THRESHOLD == 1.0, (
            f"IV_RV_THRESHOLD should be 1.0 (no edge buying at IV > RV), got {config.IV_RV_THRESHOLD}"
        )

    def test_roc_threshold_in_risk_params(self):
        """risk_params.json must contain roc_threshold=1.5 for runtime tunability."""
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "performance", "risk_params.json")
        rp = json.load(open(path))
        assert "roc_threshold" in rp, "roc_threshold must be in risk_params.json"
        assert rp["roc_threshold"] == 1.5, (
            f"risk_params.json roc_threshold should be 1.5, got {rp['roc_threshold']}"
        )

    def test_iv_rv_threshold_in_risk_params(self):
        """risk_params.json must contain iv_rv_threshold=1.0 for runtime tunability."""
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "performance", "risk_params.json")
        rp = json.load(open(path))
        assert "iv_rv_threshold" in rp, "iv_rv_threshold must be in risk_params.json"
        assert rp["iv_rv_threshold"] == 1.0, (
            f"risk_params.json iv_rv_threshold should be 1.0, got {rp['iv_rv_threshold']}"
        )

    def test_roc_gate_blocks_weak_momentum(self):
        """QuantSignalAgent must skip a ticker whose 5d ROC is below 1.5% threshold."""
        import pandas as pd
        import numpy as np
        from agents.quant_signal import QuantSignalAgent

        # 260 bars uptrend but last 5 days nearly flat (+0.5% ROC)
        dates = pd.date_range("2025-01-01", periods=260)
        close = list(np.linspace(100, 128, 255)) + [128, 128.2, 128.3, 128.4, 128.64]
        df = pd.DataFrame({
            "open":   [c * 0.99 for c in close],
            "high":   [c * 1.01 for c in close],
            "low":    [c * 0.98 for c in close],
            "close":  close,
            "volume": [1_000_000] * 260,
        }, index=dates)

        expiry = (pd.Timestamp.today() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        chain = pd.DataFrame([{
            "symbol": f"TEST{expiry.replace('-','')}C00140000",
            "expiration": expiry, "strike": 140.0, "option_type": "call",
            "delta": 0.35, "bid": 1.0, "ask": 1.1,
            "iv": 0.20, "open_interest": 500, "volume": 100,
        }])

        agent = QuantSignalAgent()
        rp = {"roc_threshold": 1.5, "iv_rv_threshold": 2.0, "adx_threshold": 0.0,
              "volume_threshold": 0.0, "min_signal_score": 0}
        signal = agent.run("TEST", df, chain, risk_params=rp)

        # ROC_5d ≈ (128.64/128 - 1)*100 ≈ +0.5% which is < 1.5% threshold → should skip
        assert signal.roc_5d is not None, "roc_5d should be computable from 260-bar series"
        assert abs(signal.roc_5d) < 1.5, (
            f"Expected ROC < 1.5% for this fixture, got {signal.roc_5d:.2f}% — "
            "check the close price series in _make_ohlcv"
        )
        assert signal.direction == "skip", (
            f"ROC={signal.roc_5d:.2f}% < 1.5% threshold should produce skip, got '{signal.direction}' "
            f"(score={signal.signal_score}, gates: vol={signal.volatility_gate}, "
            f"trend={signal.trend_gate}, mom={signal.momentum_gate})"
        )


class TestRiskRewardRatio:
    """P6: SL/TP must provide at least 3:1 R/R (breaks even at ~25% win rate)."""

    def _load_risk_params(self):
        import json, os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "performance", "risk_params.json")
        return json.load(open(path))

    def test_stop_loss_in_risk_params(self):
        """risk_params.json stop_loss_pct must be -0.15 (tightened from -0.20)."""
        rp = self._load_risk_params()
        assert rp["stop_loss_pct"] == -0.15, (
            f"stop_loss_pct should be -0.15, got {rp['stop_loss_pct']}"
        )

    def test_take_profit_in_risk_params(self):
        """risk_params.json take_profit_pct must be 0.45 (raised from 0.25)."""
        rp = self._load_risk_params()
        assert rp["take_profit_pct"] == 0.45, (
            f"take_profit_pct should be 0.45, got {rp['take_profit_pct']}"
        )

    def test_rr_ratio_at_least_3_to_1(self):
        """R/R ratio (TP / abs(SL)) must be >= 3.0."""
        rp = self._load_risk_params()
        sl = abs(rp["stop_loss_pct"])
        tp = rp["take_profit_pct"]
        rr = tp / sl
        assert rr >= 3.0, (
            f"R/R ratio should be >= 3.0, got {rr:.2f} (SL={rp['stop_loss_pct']}, TP={tp})"
        )

    def test_default_risk_params_updated(self):
        """DEFAULT_RISK_PARAMS in tracker.py must match the new SL/TP values."""
        from performance.tracker import DEFAULT_RISK_PARAMS
        assert DEFAULT_RISK_PARAMS["stop_loss_pct"] == -0.15, (
            f"DEFAULT_RISK_PARAMS stop_loss_pct should be -0.15, got {DEFAULT_RISK_PARAMS['stop_loss_pct']}"
        )
        assert DEFAULT_RISK_PARAMS["take_profit_pct"] == 0.45, (
            f"DEFAULT_RISK_PARAMS take_profit_pct should be 0.45, got {DEFAULT_RISK_PARAMS['take_profit_pct']}"
        )

    def test_sl_ceil_tightened(self):
        """EOD learning SL_CEIL must be -0.35 (was -0.55 — too deep for options with theta decay)."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "performance", "tracker.py")
        source = open(path).read()
        assert "SL_CEIL  = -0.35" in source or "SL_CEIL = -0.35" in source, (
            "SL_CEIL in tracker.py must be -0.35 (tightened from -0.55)"
        )

    def test_position_monitor_base_stop_loss_default(self):
        """position_monitor.py BASE_STOP_LOSS_PCT fallback must be -0.15."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "agents", "position_monitor.py")
        source = open(path).read()
        assert '("stop_loss_pct", -0.15)' in source, (
            "position_monitor.py BASE_STOP_LOSS_PCT fallback should be -0.15"
        )

    def test_position_monitor_base_take_profit_default(self):
        """position_monitor.py BASE_TAKE_PROFIT_PCT fallback must be 0.45."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "agents", "position_monitor.py")
        source = open(path).read()
        assert '("take_profit_pct", 0.45)' in source, (
            "position_monitor.py BASE_TAKE_PROFIT_PCT fallback should be 0.45"
        )

    def test_risk_manager_base_stop_loss_default(self):
        """risk_manager.py fallback defaults must match position_monitor.py (no split-brain)."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "agents", "risk_manager.py")
        source = open(path).read()
        assert '("stop_loss_pct", -0.15)' in source, (
            "risk_manager.py BASE_STOP_LOSS_PCT fallback should be -0.15 (matches position_monitor.py)"
        )
        assert '("take_profit_pct", 0.45)' in source, (
            "risk_manager.py BASE_TAKE_PROFIT_PCT fallback should be 0.45 (matches position_monitor.py)"
        )


class TestSpyBearPenalty:
    """P7: SPY bear macro trend should apply -2 score penalty to calls (not block them)."""

    def _make_ohlcv(self, bars=260):
        """Uptrend OHLCV fixture: 260 bars, price well above EMA200, ROC ≥ 1.5%."""
        import pandas as pd
        import numpy as np
        dates = pd.date_range("2025-01-01", periods=bars)
        # Strong uptrend: start at 100, end ~145 with a clear +2% last-5-day move
        close = list(np.linspace(100, 140, bars - 5)) + [140, 141, 141.5, 142, 142.8]
        df = pd.DataFrame({
            "open":   [c * 0.99 for c in close],
            "high":   [c * 1.015 for c in close],
            "low":    [c * 0.985 for c in close],
            "close":  close,
            "volume": [2_000_000] * bars,
        }, index=dates)
        return df

    def _make_chain(self):
        """Options chain fixture with a valid call contract."""
        import pandas as pd
        expiry = (pd.Timestamp.today() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        return pd.DataFrame([{
            "symbol": f"TEST{expiry.replace('-', '')}C00150000",
            "expiration": expiry,
            "strike": 150.0,
            "option_type": "call",
            "delta": 0.35,
            "bid": 1.20,
            "ask": 1.30,
            "iv": 0.22,
            "open_interest": 600,
            "volume": 150,
        }])

    def _base_rp(self, min_score=0):
        """Risk params that bypass most gates so we can isolate the bear penalty."""
        return {
            "roc_threshold": 1.5,
            "iv_rv_threshold": 99.0,   # bypass vol gate (sentinel)
            "adx_threshold": 0.0,
            "volume_threshold": 0.0,
            "min_signal_score": min_score,
        }

    def test_bear_trend_penalizes_call_by_2(self):
        """Call in bear market must score exactly -2 lower than call in unknown market."""
        from agents.quant_signal import QuantSignalAgent
        agent = QuantSignalAgent()
        ohlcv = self._make_ohlcv()
        chain = self._make_chain()
        rp = self._base_rp(min_score=-10)  # very low threshold so Gate D always passes

        sig_unknown = agent.run("TEST", ohlcv, chain, spy_trend="unknown", risk_params=rp)
        sig_bear = agent.run("TEST", ohlcv, chain, spy_trend="bear", risk_params=rp)

        # Both should produce a direction (not skip), since hard block is removed
        assert sig_unknown.direction == "buy_call", (
            f"Expected buy_call for unknown trend, got '{sig_unknown.direction}'"
        )
        assert sig_bear.direction == "buy_call", (
            f"Bear trend should no longer hard-block calls; got '{sig_bear.direction}' "
            f"(skip_reason={sig_bear.skip_reason})"
        )

        delta = sig_unknown.signal_score - sig_bear.signal_score
        assert delta == 2, (
            f"Bear-trend call should score exactly 2 less than unknown-trend call; "
            f"got unknown={sig_unknown.signal_score}, bear={sig_bear.signal_score}, delta={delta}"
        )

    def test_bear_trend_does_not_penalize_put(self):
        """Put in bear market must not receive the -2 penalty."""
        import pandas as pd
        import numpy as np
        from agents.quant_signal import QuantSignalAgent
        agent = QuantSignalAgent()
        rp = self._base_rp(min_score=-10)

        # Build a downtrend so di_direction resolves to buy_put and price > EMA200 is satisfied.
        bars = 260
        dates = pd.date_range("2025-01-01", periods=bars)
        # Downtrend: start at 200, end ~100; last 5 days drop ~2%
        close = list(np.linspace(200, 105, bars - 5)) + [105, 104.5, 103.8, 103.2, 102.9]
        ohlcv = pd.DataFrame({
            "open":   [c * 1.01 for c in close],
            "high":   [c * 1.015 for c in close],
            "low":    [c * 0.985 for c in close],
            "close":  close,
            "volume": [2_000_000] * bars,
        }, index=dates)

        expiry = (pd.Timestamp.today() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        chain = pd.DataFrame([{
            "symbol": f"TEST{expiry.replace('-', '')}P00090000",
            "expiration": expiry,
            "strike": 90.0,
            "option_type": "put",
            "delta": -0.35,
            "bid": 1.20,
            "ask": 1.30,
            "iv": 0.22,
            "open_interest": 600,
            "volume": 150,
        }])

        sig_unknown = agent.run("TEST", ohlcv, chain, spy_trend="unknown", risk_params=rp)
        sig_bear = agent.run("TEST", ohlcv, chain, spy_trend="bear", risk_params=rp)

        assert sig_unknown.direction == "buy_put", (
            f"Expected buy_put, got {sig_unknown.direction} (skip: {sig_unknown.skip_reason})"
        )
        assert sig_bear.direction == "buy_put", (
            f"Expected buy_put, got {sig_bear.direction} (skip: {sig_bear.skip_reason})"
        )
        assert sig_unknown.signal_score == sig_bear.signal_score, (
            f"Put score must be unaffected by bear trend; "
            f"unknown={sig_unknown.signal_score}, bear={sig_bear.signal_score}"
        )

    def test_call_in_bear_with_high_score_still_passes_gate_d(self):
        """A strong call setup in bear market must pass Gate D despite the -2 penalty."""
        from agents.quant_signal import QuantSignalAgent
        agent = QuantSignalAgent()
        ohlcv = self._make_ohlcv()
        chain = self._make_chain()
        # min_score = 2 means even after -2 penalty, a score of 2+ in unknown would give 0+ in bear
        # We set min_score low enough that we know the base score passes, and bear score also passes
        # by checking: unknown_score - 2 >= min_score
        rp_unknown = self._base_rp(min_score=0)
        sig_unknown = agent.run("TEST", ohlcv, chain, spy_trend="unknown", risk_params=rp_unknown)

        base_score = sig_unknown.signal_score
        # Set min_score to (base_score - 2) — this is exactly the bear score, must still pass
        min_score_for_test = base_score - 2
        rp_bear = self._base_rp(min_score=min_score_for_test)
        sig_bear = agent.run("TEST", ohlcv, chain, spy_trend="bear", risk_params=rp_bear)

        assert sig_bear.direction == "buy_call", (
            f"Call in bear market with sufficient score should pass Gate D; "
            f"got '{sig_bear.direction}' (score={sig_bear.signal_score}, "
            f"min_score={min_score_for_test}, skip_reason={sig_bear.skip_reason})"
        )

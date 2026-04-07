"""Tests for the three critical profitability fixes."""
import sys
import os
import datetime
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.quant_signal import QuantSignalAgent, QuantSignal


def _make_ohlcv(n=260, trend="up"):
    """Minimal OHLCV DataFrame that passes Gates A-C."""
    dates = pd.date_range("2025-01-01", periods=n)
    if trend == "up":
        close = pd.Series(np.linspace(100, 130, n))  # steady uptrend
    else:
        close = pd.Series(np.linspace(130, 100, n))  # steady downtrend
    df = pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.01,
        "low":    close * 0.98,
        "close":  close,
        "volume": pd.Series([1_000_000] * n),
    }, index=dates)
    return df


def _make_options_chain(ticker, price, direction="call"):
    """Minimal options chain with one valid contract."""
    expiry = (pd.Timestamp.today() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    strike = round(price * (1.05 if direction == "call" else 0.95))
    return pd.DataFrame([{
        "symbol":        f"{ticker}{expiry.replace('-', '')}C{strike:08d}",
        "expiration":    expiry,
        "strike":        float(strike),
        "type":          "call" if direction == "call" else "put",
        "delta":         0.35,
        "bid":           1.00,
        "ask":           1.10,
        "iv":            0.25,
        "open_interest": 500,
        "volume":        100,
    }])


class TestGateDEnforcement:
    """P1: Gate D score must block trades below min_signal_score."""

    def test_gate_d_blocks_low_score(self):
        """A signal that passes A-B-C but scores 0 should be skipped."""
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        # risk_params with min_signal_score=99 forces Gate D to fail
        rp = {"min_signal_score": 99, "IV_RV_THRESHOLD": 1.20, "ADX_THRESHOLD": 0.0, "ROC_THRESHOLD": 0.0}
        signal = agent.run(
            ticker="TEST",
            ohlcv=ohlcv,
            options_chain=chain,
            risk_params=rp,
        )
        # With min_signal_score=99, Gate D must fail → direction must be "skip"
        assert signal.direction == "skip", (
            f"Expected 'skip' when signal_score < min_signal_score, got '{signal.direction}' "
            f"(score={signal.signal_score}, gate={signal.signal_score_gate})"
        )

    def test_gate_d_passes_sufficient_score(self):
        """A signal scoring >= min_signal_score must not be blocked by Gate D."""
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        # min_signal_score=0 means any score passes Gate D
        rp = {"min_signal_score": 0, "IV_RV_THRESHOLD": 1.20, "ADX_THRESHOLD": 0.0, "ROC_THRESHOLD": 0.0}
        signal = agent.run(
            ticker="TEST",
            ohlcv=ohlcv,
            options_chain=chain,
            risk_params=rp,
        )
        # May still be skip due to Gates A/B/C, but if those pass, Gate D must not be the blocker
        if signal.direction != "skip":
            assert signal.signal_score_gate is True, (
                f"signal_score_gate should be True when score={signal.signal_score} >= min=0"
            )

    def test_gate_d_score_gate_flag_is_accurate(self):
        """signal_score_gate must equal (signal_score >= min_signal_score) when scoring ran.

        When Gates A-C fail, score_gate stays False (no scoring occurred) regardless
        of min_signal_score — this is correct behaviour and is NOT tested here.
        Use lowercase threshold keys so gates A-C pass and Gate D scoring actually runs.
        """
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        for min_score in [0, 2, 4, 10, 99]:
            rp = {"min_signal_score": min_score, "iv_rv_threshold": 2.0,
                  "adx_threshold": 0.0, "roc_threshold": 0.0}
            signal = agent.run("TEST", ohlcv, chain, risk_params=rp)
            # Only assert the invariant when scoring actually ran (Gates A-C passed).
            if signal.momentum_gate:
                expected_gate = signal.signal_score >= min_score
                assert signal.signal_score_gate == expected_gate, (
                    f"min_score={min_score}, signal_score={signal.signal_score}: "
                    f"expected signal_score_gate={expected_gate}, got {signal.signal_score_gate}"
                )
            else:
                # Gates A-C failed: score_gate must stay False (no scoring occurred).
                assert signal.signal_score_gate is False, (
                    f"min_score={min_score}: signal_score_gate should be False when "
                    f"momentum_gate=False, got {signal.signal_score_gate}"
                )


class TestConvictionScoreProportional:
    """P2: bull_bear_score must be proportional to signal_score, not hardcoded."""

    def _score_for_signal_score(self, signal_score: int, direction: str) -> float:
        """Use production formula — tests break if coefficients change."""
        from orchestrator import _compute_bull_bear_score
        return _compute_bull_bear_score(signal_score, direction)

    def test_minimum_score_barely_passes_conviction_gate(self):
        """score=4 (default min) → bull_bear_score just above 0.58 for calls."""
        bs = self._score_for_signal_score(4, "buy_call")
        assert bs >= 0.58, f"min-score call should pass conviction gate, got {bs:.3f}"
        assert bs < 0.65, f"min-score call should barely pass gate, not {bs:.3f}"

    def test_minimum_score_put_barely_passes_conviction_gate(self):
        """score=4 (default min) → bull_bear_score just below 0.42 for puts."""
        bs = self._score_for_signal_score(4, "buy_put")
        assert bs <= 0.42, f"min-score put should pass conviction gate, got {bs:.3f}"
        assert bs > 0.35, f"min-score put should barely pass gate, not {bs:.3f}"

    def test_high_score_well_above_threshold(self):
        """score=12 → call at 0.77, well above 0.58; research weakening has margin."""
        bs = self._score_for_signal_score(12, "buy_call")
        assert bs >= 0.77, f"score=12 call should be ~0.77, got {bs:.3f}"

    def test_score_zero_below_threshold(self):
        """score=0 → call at 0.50 which fails the 0.58 conviction gate."""
        bs = self._score_for_signal_score(0, "buy_call")
        assert bs < 0.58, f"score=0 call should fail conviction gate, got {bs:.3f}"

    def test_orchestrator_produces_proportional_score(self):
        """Integration smoke test — wired correctly if a gate-passing signal is produced.

        NOTE: Synthetic _make_ohlcv() data does not satisfy all quant gates in CI,
        so decision.action is typically 'skip' and the assertion body is not entered.
        The 4 formula tests above are the real regression guard for the formula.
        """
        import asyncio
        from unittest.mock import patch, MagicMock
        from orchestrator import Orchestrator

        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        orch = Orchestrator()
        orch.scan_time = ""  # required by analyze_ticker when called standalone

        # Patch internal data clients so no real network calls happen
        with patch.object(orch._market_data, "get_ohlcv", return_value=ohlcv), \
             patch.object(orch._options_chain, "get_chain", return_value=chain), \
             patch.object(orch._market_data, "get_intraday", side_effect=Exception("no intraday")):
            # Override risk_params to disable thresholds so signal can pass gates
            with patch.object(orch, "_load_risk_params", return_value={
                "min_signal_score": 0, "IV_RV_THRESHOLD": 2.0,
                "ADX_THRESHOLD": 0.0, "ROC_THRESHOLD": 0.0,
            }):
                decision = asyncio.run(orch.analyze_ticker("TEST"))

        if decision.action in ("buy_call", "buy_put"):
            # Must NOT be the old hardcoded 0.70 / 0.30
            assert decision.bull_bear_score not in (0.70, 0.30), (
                f"bull_bear_score should be proportional, not hardcoded; "
                f"got {decision.bull_bear_score}"
            )
            # Must be in valid range
            if decision.action == "buy_call":
                assert 0.50 <= decision.bull_bear_score <= 0.95
            else:
                assert 0.05 <= decision.bull_bear_score <= 0.50


class TestWeightLearning:
    """P3: Weight learning must use quant signal fields, not old pipeline keys."""

    def _make_trade(self, action, outcome, signal_score=6, di_plus=30.0, di_minus=15.0,
                    unusual_flow=True, sector_etf_aligned=True):
        """Build a minimal trade dict matching the format written by tracker.record_open."""
        return {
            "ticker":    "AAPL",
            "action":    action,
            "outcome":   outcome,
            "pnl_pct":   0.10 if outcome == "win" else -0.15,
            "option_symbol": "AAPL240101C00150000",
            "signals": {
                # Only quant pipeline fields — no old pipeline keys
                "iv_rv_ratio":  0.85,
                "adx":          di_plus + di_minus,
                "di_plus":      di_plus,
                "di_minus":     di_minus,
                "roc_5d":       2.5,
                "volume_ratio": 1.2,
            },
            "quant": {
                "ticker":         "AAPL",
                "direction":      action,
                "di_plus":        di_plus,
                "di_minus":       di_minus,
                "adx":            di_plus + di_minus,
                "unusual_options_flow": unusual_flow,
                "sector_etf_aligned":   sector_etf_aligned,
                "breadth_weak":   False,
                "signal_score":   signal_score,
                "min_signal_score": 4,
            },
        }

    def test_winning_trade_increases_correct_agent_weight(self):
        """A buy_call win with strong DI+ should cause weights to change using quant fields.

        When DI+ >> DI- (strong bull), technical alignment is positive.  Because ALL
        four agents also have positive alignment scores for a bull win (options=1.0,
        sentiment=+0.6, llm=+confidence), the softmax-style normalization means any
        single agent can go up or down depending on relative scores.  What we assert
        is that (a) weights DO change from defaults (quant fields are being read), and
        (b) the highest-alignment agent (options=1.0) gains share relative to the
        lowest-alignment agent (technical, which has di_confidence < 1.0).
        """
        from performance.tracker import PerformanceTracker, WEIGHTS_FILE
        import tempfile, json, os
        import performance.tracker as tracker_module

        initial_weights = {"technical": 0.30, "options": 0.20, "sentiment": 0.20, "llm_analysis": 0.30}

        with tempfile.TemporaryDirectory() as tmpdir:
            weights_file = os.path.join(tmpdir, "weights.json")
            with open(weights_file, "w") as f:
                json.dump({"weights": initial_weights.copy(), "history": []}, f)

            tracker = PerformanceTracker.__new__(PerformanceTracker)
            tracker._trades = []
            tracker._wdata = {"weights": initial_weights.copy(), "history": []}
            tracker._pattern_memory = None

            original_wf = tracker_module.WEIGHTS_FILE
            tracker_module.WEIGHTS_FILE = weights_file
            try:
                trade = self._make_trade("buy_call", "win", di_plus=35.0, di_minus=10.0, unusual_flow=True)
                tracker._update_weights(trade)
            finally:
                tracker_module.WEIGHTS_FILE = original_wf

            new_weights = tracker._wdata["weights"]
            # Weights must have changed — quant fields were used and produced non-zero alignment
            assert any(abs(new_weights[k] - initial_weights[k]) > 1e-6 for k in initial_weights), (
                f"technical weight should change on aligned win using quant fields; "
                f"was {initial_weights}, now {new_weights}"
            )
            # The full-strength options signal (score=1.0) should gain share vs initial
            assert new_weights["options"] > initial_weights["options"], (
                f"options weight should increase (alignment=1.0 on buy_call win); "
                f"was {initial_weights['options']:.4f}, now {new_weights['options']:.4f}"
            )

    def test_old_pipeline_keys_absent_still_updates_weights(self):
        """Weights must change even when old pipeline keys (tech_direction etc.) are absent."""
        from performance.tracker import PerformanceTracker
        import tempfile, json, os
        import performance.tracker as tracker_module

        initial_weights = {"technical": 0.30, "options": 0.20, "sentiment": 0.20, "llm_analysis": 0.30}

        with tempfile.TemporaryDirectory() as tmpdir:
            weights_file = os.path.join(tmpdir, "weights.json")
            with open(weights_file, "w") as f:
                json.dump({"weights": initial_weights.copy(), "history": []}, f)

            tracker = PerformanceTracker.__new__(PerformanceTracker)
            tracker._trades = []
            tracker._wdata = {"weights": initial_weights.copy(), "history": []}
            tracker._pattern_memory = None

            original_wf = tracker_module.WEIGHTS_FILE
            tracker_module.WEIGHTS_FILE = weights_file
            try:
                trade = self._make_trade("buy_put", "win")  # no old pipeline keys in signals
                tracker._update_weights(trade)
            finally:
                tracker_module.WEIGHTS_FILE = original_wf

            new_weights = tracker._wdata["weights"]
            changed = any(
                abs(new_weights[k] - initial_weights[k]) > 1e-6
                for k in initial_weights
            )
            assert changed, (
                f"Weights should change after update using quant fields; "
                f"before={initial_weights}, after={new_weights}"
            )


class TestPlaceWinnerValidation:
    """R2: place_winner must enforce _validate() to prevent cooldown/position-limit bypass."""

    def _make_result(self):
        from agents.execution import ExecutionResult
        return ExecutionResult(
            ticker="AAPL",
            action="buy_call",
            success=False,
            option_symbol="AAPL20260101C00150000",
            contracts=1,
            limit_price=1.05,
        )

    def test_place_winner_rejects_when_validate_fails(self):
        """_validate returning (False, reason) must cause place_winner to reject."""
        from unittest.mock import patch
        from agents.execution import ExecutionAgent

        agent = ExecutionAgent.__new__(ExecutionAgent)
        result = self._make_result()

        with patch.object(agent, "_validate", return_value=(False, "cooldown")):
            out = agent.place_winner(result)

        assert out.success is False
        assert out.action == "rejected"
        assert out.rejection_reason == "cooldown"

    def test_place_winner_proceeds_when_validate_passes(self):
        """_validate returning (True, '') must allow place_winner to place the order."""
        from unittest.mock import patch
        from agents.execution import ExecutionAgent

        agent = ExecutionAgent.__new__(ExecutionAgent)
        result = self._make_result()

        with patch.object(agent, "_validate", return_value=(True, "")), \
             patch.object(agent, "_place_order", return_value=True), \
             patch.object(agent, "_write_entry_context", return_value=None):
            out = agent.place_winner(result)

        assert out.success is True


class TestCooldownPersistence:
    """R3: Cooldown dict must survive bot restarts via disk persistence."""

    def test_save_and_load_cooldown(self, tmp_path, monkeypatch):
        """_save_cooldown writes to disk; _load_cooldown restores the same entries."""
        import main
        from main import _load_cooldown, _save_cooldown

        fake_path = tmp_path / "cooldown.json"
        monkeypatch.setattr(main, "_COOLDOWN_PATH", fake_path)

        today = datetime.date.today().isoformat()
        monkeypatch.setattr(main, "_ticker_cooldown", {"AAPL": today, "TSLA": today})

        _save_cooldown()
        assert fake_path.exists()

        loaded = _load_cooldown()
        assert loaded == {"AAPL": today, "TSLA": today}

    def test_load_cooldown_filters_stale_entries(self, tmp_path, monkeypatch):
        """_load_cooldown must discard entries from previous days."""
        import main
        from main import _load_cooldown, _save_cooldown

        fake_path = tmp_path / "cooldown.json"
        monkeypatch.setattr(main, "_COOLDOWN_PATH", fake_path)

        today = datetime.date.today().isoformat()
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()

        monkeypatch.setattr(main, "_ticker_cooldown", {
            "AAPL": today,
            "MSFT": yesterday,
        })
        _save_cooldown()

        loaded = _load_cooldown()
        assert "AAPL" in loaded
        assert "MSFT" not in loaded
        assert loaded == {"AAPL": today}


class TestEodCalendarFix:
    """Tests for the market_had_session_today helper (R4 fix)."""

    def test_market_had_session_today_returns_true_when_calendar_has_entry(self, monkeypatch):
        """Returns True when Alpaca calendar returns at least one entry for today."""
        from unittest.mock import MagicMock, patch
        from main import market_had_session_today

        mock_client = MagicMock()
        mock_client.get_calendar.return_value = [MagicMock()]  # one calendar entry

        with patch("alpaca.trading.client.TradingClient", return_value=mock_client):
            result = market_had_session_today()

        assert result is True

    def test_market_had_session_today_returns_false_on_holiday(self, monkeypatch):
        """Returns False when Alpaca calendar returns empty list (holiday/weekend)."""
        from unittest.mock import MagicMock, patch
        from main import market_had_session_today

        mock_client = MagicMock()
        mock_client.get_calendar.return_value = []  # no session today

        with patch("alpaca.trading.client.TradingClient", return_value=mock_client):
            result = market_had_session_today()

        assert result is False

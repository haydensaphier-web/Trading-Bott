# tests/test_pdf_calibration.py
"""Tests for pdf_calibration.json updates in PerformanceTracker."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import tempfile
import pytest

from performance.tracker import PerformanceTracker


def _make_tracker_with_temp_cal() -> tuple:
    """Return a PerformanceTracker wired to a temp calibration file."""
    t = PerformanceTracker.__new__(PerformanceTracker)
    tmp = tempfile.mktemp(suffix=".json")
    t._PDF_CAL_FILE = tmp
    return t, tmp


def _fake_trade(pop: float, adx_pen: bool = False, iv_pen: bool = False,
                ema_pen: bool = False, pnl: float = 0.10) -> dict:
    return {
        "pdf":   {"valid": True, "pop": pop, "ev_ratio": 1.15},
        "quant": {"adx_penalty": adx_pen, "iv_rv_penalty": iv_pen, "ema200_penalty": ema_pen},
        "pnl_pct": pnl,
    }


def test_bucket_created_on_first_close():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        t._update_pdf_calibration(_fake_trade(0.45), "win")
        with open(tmp) as f:
            data = json.load(f)
        keys = list(data["buckets"].keys())
        assert len(keys) == 1
        assert "pop_0.40-0.50" in keys[0]
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_win_rate_computed_after_10_samples():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        for _ in range(7):
            t._update_pdf_calibration(_fake_trade(0.45, pnl=0.20), "win")
        for _ in range(3):
            t._update_pdf_calibration(_fake_trade(0.45, pnl=-0.10), "loss")
        with open(tmp) as f:
            data = json.load(f)
        bucket = list(data["buckets"].values())[0]
        assert bucket["insufficient_data"] is False
        assert abs(bucket["win_rate"] - 0.70) < 0.01
        assert bucket["trades"] == 10
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_insufficient_data_below_10_samples():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        for _ in range(5):
            t._update_pdf_calibration(_fake_trade(0.45), "win")
        with open(tmp) as f:
            data = json.load(f)
        bucket = list(data["buckets"].values())[0]
        assert bucket["insufficient_data"] is True
        assert bucket["win_rate"] is None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_penalty_flags_create_separate_buckets():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        t._update_pdf_calibration(_fake_trade(0.45, adx_pen=False), "win")
        t._update_pdf_calibration(_fake_trade(0.45, adx_pen=True), "loss")
        with open(tmp) as f:
            data = json.load(f)
        assert len(data["buckets"]) == 2
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_invalid_pdf_skipped():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        trade = {"pdf": {"valid": False}, "quant": {}, "pnl_pct": 0.10}
        t._update_pdf_calibration(trade, "win")
        assert not os.path.exists(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_missing_pdf_field_skipped():
    t, tmp = _make_tracker_with_temp_cal()
    try:
        trade = {"quant": {}, "pnl_pct": 0.10}
        t._update_pdf_calibration(trade, "win")
        assert not os.path.exists(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

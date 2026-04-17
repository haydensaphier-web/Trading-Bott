import pytest
from unittest.mock import patch
import numpy as np
from agents.jepa_agent import JEPAPredictiveAgent, JEPAResult
from agents.jepa.features import MarketFeatureVector, CONTEXT_BARS, FEATURE_DIM


def _make_fv(valid: bool = True, reason: str = "") -> MarketFeatureVector:
    return MarketFeatureVector(
        features=np.zeros((CONTEXT_BARS, FEATURE_DIM), dtype=np.float32),
        valid=valid,
        skip_reason=reason,
    )


def test_returns_jepa_result_on_success():
    agent = JEPAPredictiveAgent()
    mock_response = {
        "valid": True,
        "model_version": "abc123",
        "mean_return_1h": 0.002,
        "cvar_5_1h": -0.015,
        "p_win_1h": 0.58,
        "mean_return_1d": 0.005,
        "cvar_5_1d": -0.025,
        "p_win_1d": 0.60,
        "ensemble_std": 0.008,
        "iv_change_1d_median": -0.02,
    }
    with patch.object(agent._client, "rollout", return_value=mock_response):
        result = agent.predict(
            feature_vector=_make_fv(),
            iv_rank=45.0,
            iv_rv_ratio=0.90,
            adx=32.0,
            di_spread=0.10,
        )
    assert isinstance(result, JEPAResult)
    assert result.valid
    assert result.cvar_5_1d == pytest.approx(-0.025)
    assert result.p_win_1d == pytest.approx(0.60)


def test_returns_invalid_on_service_down():
    agent = JEPAPredictiveAgent()
    with patch.object(agent._client, "rollout", side_effect=ConnectionError("refused")):
        result = agent.predict(
            feature_vector=_make_fv(),
            iv_rank=45.0,
            iv_rv_ratio=0.90,
            adx=32.0,
            di_spread=0.10,
        )
    assert not result.valid
    assert result.skip_reason != ""


def test_returns_invalid_on_invalid_feature_vector():
    agent = JEPAPredictiveAgent()
    result = agent.predict(
        feature_vector=_make_fv(valid=False, reason="insufficient data"),
        iv_rank=50.0, iv_rv_ratio=1.0, adx=25.0, di_spread=0.0,
    )
    assert not result.valid
    assert "insufficient data" in result.skip_reason


def test_to_dict_keys():
    r = JEPAResult(valid=True, cvar_5_1d=-0.02, p_win_1d=0.6)
    d = r.to_dict()
    assert "jepa_valid" in d
    assert "jepa_cvar_5_1d" in d
    assert d["jepa_valid"] is True

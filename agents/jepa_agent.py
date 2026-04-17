"""
JEPA Predictive Agent
=====================
Shadow agent — runs after quant gates pass, logs predictions, NEVER influences
trade decisions or sizing. Same integration pattern as TabPFNPredictor.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.jepa.client import JEPAClient
from agents.jepa.features import MarketFeatureVector
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class JEPAResult:
    valid: bool
    skip_reason: str = ""
    model_version: str = ""
    mean_return_1h: float = 0.0
    cvar_5_1h: float = 0.0
    p_win_1h: float = 0.5
    mean_return_1d: float = 0.0
    cvar_5_1d: float = 0.0
    p_win_1d: float = 0.5
    ensemble_std: float = 0.0
    iv_change_1d_median: float = 0.0

    def to_dict(self) -> dict:
        return {
            "jepa_valid":              self.valid,
            "jepa_skip_reason":        self.skip_reason,
            "jepa_model_version":      self.model_version,
            "jepa_mean_return_1h":     self.mean_return_1h,
            "jepa_cvar_5_1h":          self.cvar_5_1h,
            "jepa_p_win_1h":           self.p_win_1h,
            "jepa_mean_return_1d":     self.mean_return_1d,
            "jepa_cvar_5_1d":          self.cvar_5_1d,
            "jepa_p_win_1d":           self.p_win_1d,
            "jepa_ensemble_std":       self.ensemble_std,
            "jepa_iv_change_1d_median": self.iv_change_1d_median,
        }


class JEPAPredictiveAgent:
    def __init__(self, base_url: str = "http://127.0.0.1:8001"):
        self._client = JEPAClient(base_url=base_url)

    def predict(
        self,
        feature_vector: MarketFeatureVector,
        iv_rank: float,
        iv_rv_ratio: float,
        adx: float,
        di_spread: float,
    ) -> JEPAResult:
        if not feature_vector.valid:
            return JEPAResult(valid=False, skip_reason=feature_vector.skip_reason)
        try:
            resp = self._client.rollout(
                features=feature_vector.features.tolist(),
                iv_rank=iv_rank,
                iv_rv_ratio=iv_rv_ratio,
                adx=adx,
                di_spread=di_spread,
            )
        except Exception as e:
            logger.debug(f"[JEPAAgent] service call failed: {e}")
            return JEPAResult(valid=False, skip_reason=str(e))

        if not resp.get("valid", False):
            return JEPAResult(valid=False, skip_reason=resp.get("model_version", "invalid"))

        return JEPAResult(
            valid=True,
            model_version=resp.get("model_version", ""),
            mean_return_1h=resp.get("mean_return_1h", 0.0),
            cvar_5_1h=resp.get("cvar_5_1h", 0.0),
            p_win_1h=resp.get("p_win_1h", 0.5),
            mean_return_1d=resp.get("mean_return_1d", 0.0),
            cvar_5_1d=resp.get("cvar_5_1d", 0.0),
            p_win_1d=resp.get("p_win_1d", 0.5),
            ensemble_std=resp.get("ensemble_std", 0.0),
            iv_change_1d_median=resp.get("iv_change_1d_median", 0.0),
        )

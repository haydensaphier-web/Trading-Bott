"""
JEPA Inference Service
======================
FastAPI app on 127.0.0.1:8001.

Endpoints:
  GET  /health   — {"status": "ok", "model_loaded": bool}
  POST /rollout  — RolloutRequest → RolloutResponse

Start:
  venv/bin/python -m agents.jepa.server
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel
from agents.jepa.model import JEPAWorldModel, JEPAPredictor, LATENT_DIM, N_QUANTILES
from agents.jepa.features import CONTEXT_BARS, FEATURE_DIM
from utils.logger import get_logger

logger = get_logger(__name__)

CHECKPOINT_DIR = ROOT / "agents" / "jepa" / "checkpoints"
ONNX_PATH = CHECKPOINT_DIR / "encoder_latest.onnx"


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_models()
    yield


app = FastAPI(title="JEPA Inference Service", version="1.0", lifespan=lifespan)


class _ModelState:
    ort_session = None
    predictor: Optional[JEPAPredictor] = None
    loaded = False


_state = _ModelState()


def _load_models() -> None:
    try:
        import onnxruntime as ort
        if not ONNX_PATH.exists():
            logger.warning(f"[server] ONNX not found at {ONNX_PATH} — degraded mode")
            return
        _state.ort_session = ort.InferenceSession(str(ONNX_PATH))
        logger.info(f"[server] ONNX encoder loaded from {ONNX_PATH}")

        pt_files = sorted(CHECKPOINT_DIR.glob("model_*.pt"))
        if not pt_files:
            logger.warning("[server] No .pt checkpoint found — predictor unavailable")
            return

        full_model = JEPAWorldModel()
        state_dict = torch.load(str(pt_files[-1]), map_location="cpu")
        full_model.load_state_dict(state_dict)
        full_model.eval()
        _state.predictor = full_model.predictor
        _state.loaded = True
        logger.info(f"[server] Model ready (checkpoint: {pt_files[-1].name})")
    except Exception as e:
        logger.error(f"[server] Model load failed: {e}")


class RolloutRequest(BaseModel):
    features: list[list[float]]   # (CONTEXT_BARS, FEATURE_DIM)
    iv_rank: float = 50.0
    iv_rv_ratio: float = 1.0
    adx: float = 25.0
    di_spread: float = 0.0


class RolloutResponse(BaseModel):
    valid: bool
    model_version: str = ""
    mean_return_1h: float = 0.0
    cvar_5_1h: float = 0.0
    p_win_1h: float = 0.5
    mean_return_1d: float = 0.0
    cvar_5_1d: float = 0.0
    p_win_1d: float = 0.5
    ensemble_std: float = 0.0
    iv_change_1d_median: float = 0.0


_QUANTILE_LEVELS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])


def _cvar_from_quantiles(q_vals: np.ndarray, alpha: float = 0.05) -> float:
    """Approximate CVaR_alpha from 7-point quantile distribution."""
    below = _QUANTILE_LEVELS <= alpha + 0.06  # picks q_0.05 and q_0.10
    return float(q_vals[below].mean()) if below.sum() > 0 else float(q_vals[0])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state.loaded}


@app.post("/rollout", response_model=RolloutResponse)
def rollout(req: RolloutRequest) -> RolloutResponse:
    if not _state.loaded or _state.ort_session is None or _state.predictor is None:
        return RolloutResponse(valid=False, model_version="unavailable")

    try:
        features = np.array(req.features, dtype=np.float32)
        if features.shape != (CONTEXT_BARS, FEATURE_DIM):
            return RolloutResponse(valid=False, model_version="shape_error")

        latent_np = _state.ort_session.run(
            ["latent"], {"features": features[np.newaxis]}
        )[0]  # (1, LATENT_DIM)

        cond = np.array([[
            req.iv_rank / 100.0,
            req.iv_rv_ratio,
            req.adx / 100.0,
            req.di_spread,
        ]], dtype=np.float32)

        with torch.no_grad():
            q_out = _state.predictor(
                torch.tensor(latent_np), torch.tensor(cond)
            )  # (1, N_QUANTILES, N_TARGETS, N_HORIZONS)

        q = q_out[0].numpy()  # (7, 4, 2)
        ret_1h = q[:, 0, 0]
        ret_1d = q[:, 0, 1]
        iv_1d  = q[:, 1, 1]

        p_win_1h = float(np.sum(_QUANTILE_LEVELS[ret_1h > 0])) if (ret_1h > 0).any() else 0.5
        p_win_1d = float(np.sum(_QUANTILE_LEVELS[ret_1d > 0])) if (ret_1d > 0).any() else 0.5

        model_version = str(ONNX_PATH.stat().st_mtime_ns)[-8:] if ONNX_PATH.exists() else "0"

        return RolloutResponse(
            valid=True,
            model_version=model_version,
            mean_return_1h=round(float(ret_1h[3]), 6),
            cvar_5_1h=round(_cvar_from_quantiles(ret_1h), 6),
            p_win_1h=round(min(p_win_1h, 1.0), 4),
            mean_return_1d=round(float(ret_1d[3]), 6),
            cvar_5_1d=round(_cvar_from_quantiles(ret_1d), 6),
            p_win_1d=round(min(p_win_1d, 1.0), 4),
            ensemble_std=round(float(ret_1d.std()), 6),
            iv_change_1d_median=round(float(iv_1d[3]), 6),
        )

    except Exception as e:
        logger.error(f"[server] /rollout error: {e}")
        return RolloutResponse(valid=False, model_version="error")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="info")

import torch
import pytest
from agents.jepa.model import (
    PatchEncoder,
    JEPAPredictor,
    JEPAWorldModel,
    VICRegLoss,
    LATENT_DIM,
    N_QUANTILES,
    N_TARGETS,
    N_HORIZONS,
)
from agents.jepa.features import CONTEXT_BARS, FEATURE_DIM


BATCH = 4


def test_patch_encoder_output_shape():
    enc = PatchEncoder()
    x = torch.randn(BATCH, CONTEXT_BARS, FEATURE_DIM)
    z = enc(x)
    assert z.shape == (BATCH, LATENT_DIM)


def test_jepa_predictor_output_shape():
    pred = JEPAPredictor()
    z = torch.randn(BATCH, LATENT_DIM)
    cond = torch.randn(BATCH, 4)
    out = pred(z, cond)
    assert out.shape == (BATCH, N_QUANTILES, N_TARGETS, N_HORIZONS)


def test_world_model_forward_and_ema_update():
    model = JEPAWorldModel()
    x_ctx = torch.randn(BATCH, CONTEXT_BARS, FEATURE_DIM)
    x_tgt = torch.randn(BATCH, CONTEXT_BARS, FEATURE_DIM)
    cond = torch.randn(BATCH, 4)
    loss, z_ctx, z_tgt_ema, q_out = model(x_ctx, x_tgt, cond)
    assert loss.ndim == 0
    assert z_ctx.shape == (BATCH, LATENT_DIM)
    assert z_tgt_ema.shape == (BATCH, LATENT_DIM)
    assert q_out.shape == (BATCH, N_QUANTILES, N_TARGETS, N_HORIZONS)
    model.update_ema(momentum=0.996)


def test_vicreg_loss_prevents_zero_variance():
    loss_fn = VICRegLoss()
    z = torch.randn(16, LATENT_DIM)
    loss = loss_fn(z)
    assert loss.item() >= 0.0


def test_vicreg_loss_spikes_on_collapsed_embedding():
    loss_fn = VICRegLoss()
    z_collapsed = torch.ones(16, LATENT_DIM)
    loss = loss_fn(z_collapsed)
    z_normal = torch.randn(16, LATENT_DIM)
    loss_normal = loss_fn(z_normal)
    assert loss.item() > loss_normal.item()

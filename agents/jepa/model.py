"""
JEPA World Model
================
Architecture:
  PatchEncoder     — (B, 64, 32) → (B, 64)  [context encoder f_θ]
  JEPAPredictor    — (B, 64) + cond(B,4) → (B, 7, 4, 2)  [quantile forecasts]
  JEPAWorldModel   — encoder + EMA target encoder + predictor
  VICRegLoss       — variance-covariance regularization (collapse prevention)

CPU-only, ONNX-exportable.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Constants ──────────────────────────────────────────────────────────────────
LATENT_DIM = 64
PATCH_SIZE = 8       # bars per patch → 64/8 = 8 patches
N_PATCHES = 64 // PATCH_SIZE
N_HEADS = 4
ENC_LAYERS = 2
PRED_LAYERS = 2
N_QUANTILES = 7      # τ = 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95
N_TARGETS = 4        # underlying log-ret, IV change, option mid return, option spread pct
N_HORIZONS = 2       # 1h and 1d
COND_DIM = 4         # [iv_rank_norm, iv_rv_ratio, adx_norm, di_spread_norm]


class _SinusoidalPE(nn.Module):
    def __init__(self, n_positions: int, d_model: int):
        super().__init__()
        pe = torch.zeros(n_positions, d_model)
        pos = torch.arange(n_positions).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class PatchEncoder(nn.Module):
    """
    Splits (B, CONTEXT_BARS, FEATURE_DIM) into N_PATCHES patches,
    projects each to LATENT_DIM, runs transformer layers, mean-pools to (B, LATENT_DIM).
    """

    def __init__(
        self,
        feature_dim: int = 32,
        patch_size: int = PATCH_SIZE,
        latent_dim: int = LATENT_DIM,
        n_heads: int = N_HEADS,
        n_layers: int = ENC_LAYERS,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.patch_proj = nn.Linear(feature_dim * patch_size, latent_dim)
        self.pos_enc = _SinusoidalPE(64 // patch_size, latent_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=latent_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, F = x.shape
        n_patches = T // self.patch_size
        x_patches = x.reshape(B, n_patches, self.patch_size * F)
        tokens = self.patch_proj(x_patches)
        tokens = self.pos_enc(tokens)
        tokens = self.transformer(tokens)
        return self.norm(tokens.mean(dim=1))


class JEPAPredictor(nn.Module):
    """
    Given context latent z and conditioning vector cond, predicts
    quantile distributions over N_TARGETS at N_HORIZONS.
    Output: (B, N_QUANTILES, N_TARGETS, N_HORIZONS)
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        cond_dim: int = COND_DIM,
        n_quantiles: int = N_QUANTILES,
        n_targets: int = N_TARGETS,
        n_horizons: int = N_HORIZONS,
    ):
        super().__init__()
        in_dim = latent_dim + cond_dim
        self.layers = nn.Sequential(
            nn.Linear(in_dim, latent_dim * 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim * 2),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim * 2),
        )
        self.quantile_head = nn.Linear(latent_dim * 2, n_quantiles * n_targets * n_horizons)
        self.n_quantiles = n_quantiles
        self.n_targets = n_targets
        self.n_horizons = n_horizons

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.layers(torch.cat([z, cond], dim=-1))
        out = self.quantile_head(h)
        return out.reshape(-1, self.n_quantiles, self.n_targets, self.n_horizons)


class VICRegLoss(nn.Module):
    """
    Variance-covariance regularization to prevent embedding collapse.
    Variance term forces std ≥ 1 per dimension.
    Covariance term penalizes off-diagonal correlations.
    """

    def __init__(self, lambda_var: float = 25.0, lambda_cov: float = 1.0):
        super().__init__()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, D = z.shape
        z = z - z.mean(dim=0)
        std = z.std(dim=0)
        var_loss = F.relu(1.0 - std).mean()
        cov = (z.T @ z) / (B - 1)
        diag_mask = torch.eye(D, device=z.device, dtype=torch.bool)
        cov_loss = (cov ** 2).masked_fill(diag_mask, 0.0).sum() / D
        return self.lambda_var * var_loss + self.lambda_cov * cov_loss


class JEPAWorldModel(nn.Module):
    """
    Full JEPA architecture:
      encoder f_θ        — trained via backprop
      target encoder f_θ̄ — EMA of f_θ, never backpropped
      predictor g_φ      — trained via backprop
      VICReg             — applied to context latents

    forward() → (total_loss, z_ctx, z_tgt_ema, q_out)
    Call update_ema(momentum) after each optimizer step.
    """

    def __init__(self):
        super().__init__()
        self.encoder = PatchEncoder()
        self.predictor = JEPAPredictor()
        self.vicreg = VICRegLoss()

        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        for p_online, p_target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_target.data = p_target.data * momentum + p_online.data * (1.0 - momentum)

    def forward(
        self,
        x_ctx: torch.Tensor,   # (B, CONTEXT_BARS, FEATURE_DIM)
        x_tgt: torch.Tensor,   # (B, CONTEXT_BARS, FEATURE_DIM)
        cond: torch.Tensor,    # (B, COND_DIM)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_ctx = self.encoder(x_ctx)
        with torch.no_grad():
            z_tgt = self.target_encoder(x_tgt)
        q_out = self.predictor(z_ctx, cond)
        jepa_loss = F.l1_loss(z_ctx, z_tgt)
        vicreg_loss = self.vicreg(z_ctx)
        return jepa_loss + vicreg_loss, z_ctx, z_tgt, q_out

    def encode_only(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

"""
JEPA World Model Training Script
=================================
Usage:
  venv/bin/python -m agents.jepa.train [--smoke] [--epochs N] [--tickers T1,T2,...]

  --smoke    : synthetic data, 5 epochs (CI/validation)
  --epochs N : override default (50)
  --tickers  : comma-separated list (default: expanded pretraining universe)

Two-stage pretraining approach:
  Stage 1: Equity-only encoder on expanded universe (10+ years, regime diversity)
  Stage 2 (future): Fine-tune options head on Alpaca options data (Feb 2024+)

Writes:
  agents/jepa/checkpoints/model_YYYYMMDD.pt   (full PyTorch checkpoint)
  agents/jepa/checkpoints/encoder_latest.onnx (encoder only, for inference)
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agents.jepa.features import CONTEXT_BARS, FEATURE_DIM, extract_features
from agents.jepa.model import COND_DIM, JEPAWorldModel, LATENT_DIM
from utils.logger import get_logger

logger = get_logger(__name__)

CHECKPOINT_DIR = ROOT / "agents" / "jepa" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ── Expanded pretraining universe for regime diversity ─────────────────────────
# Covers 2008, 2015, 2018, 2020, 2022, 2024-2025 across sectors + macro proxies
_PRETRAIN_UNIVERSE = [
    # Liquid large-caps
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL",
    # Sector ETFs (regime rotation signal)
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLB", "XLP",
    # High-beta single names
    "AMD", "CRM", "NFLX", "COIN", "UBER",
    # Low-beta anchors (calm regime examples)
    "JNJ", "PG", "KO", "WMT",
    # Macro proxies
    "TLT", "GLD", "UUP",
]


# ── Dataset ────────────────────────────────────────────────────────────────────

class MarketWindowDataset(Dataset):
    """
    Each sample: (context_features, future_features, cond)
    context: bars[i : i+CONTEXT_BARS]
    future:  bars[i+1 : i+CONTEXT_BARS+1]  (1-bar shifted target)
    """

    def __init__(self, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        ctx, tgt, cond = self.samples[idx]
        return (
            torch.tensor(ctx, dtype=torch.float32),
            torch.tensor(tgt, dtype=torch.float32),
            torch.tensor(cond, dtype=torch.float32),
        )


def _build_samples_from_ohlcv(
    df: pd.DataFrame,
    ticker: str,
    step: int = 5,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Slide a window over OHLCV to build (ctx, tgt, cond) pairs."""
    samples = []
    warmup = 26  # indicators need warmup bars
    min_len = CONTEXT_BARS + warmup + 1
    if len(df) < min_len:
        return samples

    # Neutral cond (no live options during training)
    cond = np.array([0.5, 1.0, 0.25, 0.0], dtype=np.float32)

    for i in range(0, len(df) - CONTEXT_BARS - warmup - 1, step):
        end_ctx = i + CONTEXT_BARS + warmup
        end_tgt = end_ctx + 1
        if end_tgt > len(df):
            break
        fv_ctx = extract_features(
            df.iloc[i:end_ctx],
            iv_rank=50.0, iv_rv_ratio=1.0, atm_iv=0.25,
            pc_oi_ratio=1.0, adx=25.0, di_plus=25.0, di_minus=25.0,
        )
        fv_tgt = extract_features(
            df.iloc[i + 1:end_tgt],
            iv_rank=50.0, iv_rv_ratio=1.0, atm_iv=0.25,
            pc_oi_ratio=1.0, adx=25.0, di_plus=25.0, di_minus=25.0,
        )
        if fv_ctx.valid and fv_tgt.valid:
            samples.append((fv_ctx.features, fv_tgt.features, cond))
    return samples


def _build_synthetic_dataset(n_tickers: int = 5, n_bars: int = 500) -> MarketWindowDataset:
    """Smoke-test dataset using synthetic random-walk prices."""
    np.random.seed(0)
    all_samples: list = []
    for _ in range(n_tickers):
        close = 100 * np.cumprod(1 + np.random.randn(n_bars) * 0.01)
        df = pd.DataFrame({
            "open":   close * (1 + np.random.randn(n_bars) * 0.002),
            "high":   close * (1 + np.abs(np.random.randn(n_bars) * 0.005)),
            "low":    close * (1 - np.abs(np.random.randn(n_bars) * 0.005)),
            "close":  close,
            "volume": np.random.randint(1_000_000, 5_000_000, n_bars).astype(float),
        })
        all_samples.extend(_build_samples_from_ohlcv(df, "SYNTHETIC"))
    return MarketWindowDataset(all_samples)


def _fetch_ohlcv_yfinance(ticker: str, years: int = 10) -> pd.DataFrame | None:
    """Fetch daily OHLCV via yfinance (free, 10+ year history)."""
    try:
        import yfinance as yf
        df = yf.download(ticker, period=f"{years}y", interval="1d",
                         progress=False, auto_adjust=True)
        if df.empty:
            return None
        df = df.rename(columns=str.lower)
        # yfinance returns MultiIndex columns when downloading single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0).str.lower()
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        return df.reset_index(drop=True)
    except Exception as e:
        logger.debug(f"[train] yfinance {ticker}: {e}")
        return None


def _fetch_ohlcv_alpaca(ticker: str, days: int = 500) -> pd.DataFrame | None:
    """Fetch daily OHLCV from Alpaca (existing bot client)."""
    try:
        from data.market_data import MarketDataClient
        return MarketDataClient().get_ohlcv(ticker, days=days)
    except Exception as e:
        logger.debug(f"[train] alpaca {ticker}: {e}")
        return None


def _build_live_dataset(tickers: list[str], use_yfinance: bool = True) -> MarketWindowDataset:
    """Fetch real OHLCV and build training dataset."""
    all_samples: list = []
    for ticker in tickers:
        df = None
        if use_yfinance:
            df = _fetch_ohlcv_yfinance(ticker, years=10)
        if df is None or len(df) < 200:
            df = _fetch_ohlcv_alpaca(ticker, days=500)
        if df is None or len(df) < 100:
            logger.warning(f"[train] {ticker}: no usable data, skipping")
            continue
        samples = _build_samples_from_ohlcv(df, ticker)
        all_samples.extend(samples)
        logger.info(f"[train] {ticker}: {len(df)} bars → {len(samples)} samples")
    return MarketWindowDataset(all_samples)


# ── Training loop ──────────────────────────────────────────────────────────────

def _train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total = 0.0
    for ctx, tgt, cond in loader:
        ctx, tgt, cond = ctx.to(device), tgt.to(device), cond.to(device)
        optimizer.zero_grad()
        loss, _, _, _ = model(ctx, tgt, cond)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.update_ema(momentum=0.996)
        total += loss.item()
    return total / max(len(loader), 1)


def _val_loss(model, loader, device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for ctx, tgt, cond in loader:
            ctx, tgt, cond = ctx.to(device), tgt.to(device), cond.to(device)
            loss, _, _, _ = model(ctx, tgt, cond)
            total += loss.item()
    return total / max(len(loader), 1)


def _export_onnx(model: JEPAWorldModel, path: Path) -> None:
    model.eval()
    dummy_x = torch.randn(1, CONTEXT_BARS, FEATURE_DIM)
    torch.onnx.export(
        model.encoder,
        dummy_x,
        str(path),
        input_names=["features"],
        output_names=["latent"],
        dynamic_axes={"features": {0: "batch"}, "latent": {0: "batch"}},
        opset_version=17,
    )
    logger.info(f"[train] ONNX encoder exported → {path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train JEPA world model")
    parser.add_argument("--smoke", action="store_true", help="Synthetic data, 5 epochs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--tickers", type=str, default="")
    parser.add_argument("--no-yfinance", action="store_true", help="Use Alpaca only")
    args = parser.parse_args()

    device = torch.device("cpu")

    if args.smoke:
        dataset = _build_synthetic_dataset()
        epochs = 5
        logger.info(f"[train] Smoke mode: {len(dataset)} samples, {epochs} epochs")
    else:
        if args.tickers:
            tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
        else:
            tickers = _PRETRAIN_UNIVERSE
        dataset = _build_live_dataset(tickers, use_yfinance=not args.no_yfinance)
        epochs = args.epochs
        logger.info(f"[train] Live mode: {len(tickers)} tickers, {len(dataset)} samples, {epochs} epochs")

    if len(dataset) < 32:
        logger.error(f"[train] Only {len(dataset)} samples — need ≥32 to train. Aborting.")
        sys.exit(1)

    # Walk-forward split: 80% train, 20% val (time-ordered)
    split = int(len(dataset) * 0.8)
    train_ds = Subset(dataset, list(range(split)))
    val_ds = Subset(dataset, list(range(split, len(dataset))))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = JEPAWorldModel().to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4
    )

    best_val = float("inf")
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        train_l = _train_one_epoch(model, train_loader, optimizer, device)
        val_l = _val_loss(model, val_loader, device)
        logger.info(f"[train] epoch {epoch:03d}/{epochs}  train={train_l:.4f}  val={val_l:.4f}")
        if val_l < best_val:
            best_val = val_l
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = CHECKPOINT_DIR / f"model_{date.today().strftime('%Y%m%d')}.pt"
    torch.save(model.state_dict(), ckpt_path)
    logger.info(f"[train] Checkpoint saved → {ckpt_path}")

    onnx_path = CHECKPOINT_DIR / "encoder_latest.onnx"
    _export_onnx(model, onnx_path)

    print(f"DONE  best_val={best_val:.4f}  ckpt={ckpt_path}  onnx={onnx_path}")


if __name__ == "__main__":
    main()

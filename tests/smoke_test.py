"""Smoke test: load the released teacher LSTM and run a forward pass.

This is a *minimal* end-to-end sanity check that the repo is installable and
the teacher LSTM weights load correctly with neuralhydrology. It does NOT
reproduce paper numbers (that requires the full Caravan dataset and the 6-step
pipeline). Use this to confirm:

  1. ``pip install -e .`` succeeded.
  2. ``neuralhydrology`` is importable.
  3. The released ``teacher_lstm_v1`` weights load without errors.
  4. A forward pass through the LSTM produces a finite tensor.

Usage
-----
    # 1. Download and extract teacher_lstm_v1.tar.gz from the GitHub release
    #    into ``runs/teacher_lstm/`` so the layout matches:
    #        runs/teacher_lstm/config.yml
    #        runs/teacher_lstm/model_epoch025.pt
    #        runs/teacher_lstm/train_data/train_data_scaler.yml
    #
    # 2. Run the smoke test:
    pytest tests/smoke_test.py
    #    or
    python tests/smoke_test.py --run_dir runs/teacher_lstm --epoch 25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

DEFAULT_RUN_DIR = Path("runs/teacher_lstm")
DEFAULT_EPOCH = 25
HIDDEN_SIZE = 256
SEQ_LEN = 365
N_DYNAMIC = 14
N_STATIC = 51


def _check_artifacts(run_dir: Path, epoch: int) -> None:
    weights = run_dir / f"model_epoch{epoch:03d}.pt"
    config = run_dir / "config.yml"
    scaler = run_dir / "train_data" / "train_data_scaler.yml"
    missing = [p for p in (weights, config, scaler) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing teacher artifacts:\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\n\nDownload teacher_lstm_v1.tar.gz from the GitHub release and "
            "extract it under runs/teacher_lstm/."
        )


def run_smoke_test(run_dir: Path, epoch: int) -> None:
    _check_artifacts(run_dir, epoch)

    from cacd.model.base_model_loader import BaseModelLoader

    loader = BaseModelLoader(run_dir=run_dir, epoch=epoch)

    cfg = loader.cfg
    model = loader.model
    device = next(model.parameters()).device

    print(f"[ok] config.yml loaded    -> hidden_size={cfg.hidden_size}")
    print(f"[ok] scaler loaded        -> {len(loader.scaler)} entries")
    print(f"[ok] CudaLSTM loaded      -> device={device}, params="
          f"{sum(p.numel() for p in model.parameters()):,}")

    assert cfg.hidden_size == HIDDEN_SIZE, (
        f"Expected hidden_size={HIDDEN_SIZE}, got {cfg.hidden_size}"
    )

    # Synthetic forward pass — random inputs of the expected shape.
    torch.manual_seed(0)
    batch = {
        "x_d": torch.randn(2, SEQ_LEN, N_DYNAMIC, device=device),
        "x_s": torch.randn(2, N_STATIC, device=device),
    }

    with torch.no_grad():
        out = model(batch)

    pred = out["y_hat"]
    assert torch.isfinite(pred).all(), "Forward pass produced non-finite values."
    print(f"[ok] forward pass         -> y_hat shape={tuple(pred.shape)}, "
          f"finite={bool(torch.isfinite(pred).all())}")
    print("\nSmoke test PASSED.")


def test_smoke_teacher_lstm():
    """Pytest entry point. Skips if the teacher bundle isn't present."""
    import pytest

    if not (DEFAULT_RUN_DIR / f"model_epoch{DEFAULT_EPOCH:03d}.pt").exists():
        pytest.skip(
            "Teacher weights not found at runs/teacher_lstm/. "
            "Download teacher_lstm_v1.tar.gz from the GitHub release."
        )
    run_smoke_test(DEFAULT_RUN_DIR, DEFAULT_EPOCH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--epoch", type=int, default=DEFAULT_EPOCH)
    args = parser.parse_args()
    run_smoke_test(args.run_dir, args.epoch)

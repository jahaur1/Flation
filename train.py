"""Training entry point for Flation (s2_ccia_timegate_floor + train-Jensen calibration).

Stage 1 (Training): Pure standardized log1p-space MSE loss with TimeGate and STE zero-flow floor.
Stage 2 (Calibration): Analytical Jensen variance correction factor estimated strictly from frozen
training-split residuals:
    factor = exp(-0.5 * sigma^2 * Var(y_train - y_hat_train))
    q_corr = max((1 + q_hat) * factor - 1, 0)

Usage:
    python train.py                                      # Train 5 sites with seed 2024 + calibrate + evaluate
    python train.py --seeds 2021 2022 2023 2024 2025     # Full 5-site x 5-seed reproduction (25 runs)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import prepare_data
from src.metrics import bias_metrics
from src.model import MODEL_IMPLEMENTATIONS, ChannelProjection, Model, checkpoint_implementation

SITES = [1015, 708, 703, 693, 626]
SEEDS = [2021, 2022, 2023, 2024, 2025]
VARIANTS = ("full", "wo_dps", "wo_inn", "wo_ccia", "wo_hfse", "wo_icsa")


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch/cuDNN random seeds for deterministic runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_base_model(
    device: torch.device, variant: str = "full", implementation: str | None = None
) -> Model:
    """Instantiate the Flation frequency-domain backbone."""
    model = Model(
        context_window=24,
        target_window=24,
        ablation=0,
        mlp_drop=0.3,
        mlp_hidden=64,
        cf_dim=48,
        cf_depth=4,
        cf_heads=6,
        cf_mlp=128,
        cf_head_dim=32,
        cf_drop=0.2,
        c_in=6,
        patch_len=6,
        stride=6,
        d_model=64,
        implementation=implementation,
    )
    if variant == "wo_dps":
        model.deformable = False
    elif variant == "wo_inn":
        model.inn = nn.Sequential(
            nn.Conv2d(12, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 6, kernel_size=3, padding=1),
        )
    elif variant == "wo_ccia":
        model.CIAA = ChannelProjection(model.linear.in_features, model.targetwindow)
    elif variant == "wo_hfse":
        model.beta = 0.0
    elif variant == "wo_icsa":
        model.use_icsa = False
    return model.to(device)


def variant_dir(root: Path, variant: str) -> Path:
    return root if variant == "full" else root / variant


def series_descriptors(seq: torch.Tensor) -> torch.Tensor:
    """Compute 6 summary statistics (mean, std, last, delta, min, max) along time."""
    mean = seq.mean(dim=-1, keepdim=True)
    std = seq.std(dim=-1, unbiased=False, keepdim=True)
    last = seq[:, -1:]
    first = seq[:, :1]
    s_min = seq.min(dim=-1, keepdim=True).values
    s_max = seq.max(dim=-1, keepdim=True).values
    return torch.cat((mean, std, last, last - first, s_min, s_max), dim=-1)


class ConstrainedE2EFlation(nn.Module):
    """Single-stage Flation with TimeGate regime anchoring and differentiable STE zero-flow floor."""

    def __init__(
        self,
        base_model: nn.Module,
        history: int = 24,
        horizon: int = 24,
        zero_flow_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.register_buffer("zero_flow_floor", torch.tensor(float(zero_flow_floor), dtype=torch.float32))

        self.anchor_linear = nn.Linear(history, horizon)
        self.anchor_mlp = nn.Sequential(
            nn.Linear(history, 64),
            nn.GELU(),
            nn.Linear(64, horizon),
        )
        nn.init.zeros_(self.anchor_mlp[-1].weight)
        nn.init.zeros_(self.anchor_mlp[-1].bias)

        self.gate_net = nn.Sequential(
            nn.Linear(history + 12, 64),
            nn.GELU(),
            nn.Linear(64, horizon),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def compute_gate(self, z: torch.Tensor) -> torch.Tensor:
        target_history = z[:, :, self.base.target_index]
        forcing_history = z[:, :, 0]
        gate_in = torch.cat(
            (target_history, series_descriptors(target_history), series_descriptors(forcing_history)),
            dim=-1,
        )
        return torch.sigmoid(self.gate_net(gate_in)).unsqueeze(1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        enhanced, fused, target_history = self.base.encode_ccia(z)
        spectrum = self.base.CIAA(enhanced[:, 1:, :, :], fused)
        y_ccia = self.base.decode_ccia(spectrum)
        y_anchor = (self.anchor_linear(target_history) + self.anchor_mlp(target_history)).unsqueeze(1)
        gate = self.compute_gate(z)
        y_raw = y_anchor + gate * (y_ccia - y_anchor)

        floor = self.zero_flow_floor.to(dtype=y_raw.dtype, device=y_raw.device)
        y_clamped = torch.clamp(y_raw, min=floor)
        return y_raw + (y_clamped - y_raw).detach()


def strict_zero_floor(scaler: StandardScaler) -> float:
    """Compute standardized zero-flow boundary safely above float32 underflow."""
    raw = np.float32(-float(scaler.mean_[0]) / float(scaler.scale_[0]))
    return float(np.nextafter(raw, np.float32(np.inf)))


def compute_loss(output_b_h_1: torch.Tensor, target_b_h: torch.Tensor) -> torch.Tensor:
    """Pure standardized log1p-space MSE loss."""
    return F.mse_loss(output_b_h_1, target_b_h.unsqueeze(2))


def run_epoch(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    model.train(optimizer is not None)
    tot_loss = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            output = model(x.float().to(device)).permute(0, 2, 1)
            loss = compute_loss(output, y.float().to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            tot_loss += float(loss.item())
    return tot_loss / len(loader)


def predict_loader(
    loader: DataLoader,
    model: ConstrainedE2EFlation,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    preds, targets = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.float().to(device)).cpu().numpy().astype(np.float64))
            targets.append(y.numpy())
    return np.concatenate(preds).reshape(-1, 24), np.concatenate(targets).reshape(-1, 24)


def inv_phys(y_std: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    arr = y_std.astype(np.float64).reshape(-1, 24)
    return np.expm1(scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape))


def compute_train_jensen_factor(
    train_loader: DataLoader,
    model: ConstrainedE2EFlation,
    q_scaler: StandardScaler,
    device: torch.device,
) -> tuple[float, float]:
    """Return (factor, train_residual_var) from training-split residuals only."""
    pred_std, true_std = predict_loader(train_loader, model, device)
    sigma = float(q_scaler.scale_[0])
    delta2 = float(np.var((true_std - pred_std).reshape(-1), ddof=1))
    factor = float(np.exp(-0.5 * (sigma ** 2) * delta2))
    return factor, delta2


def apply_jensen_postproc(q_hat: np.ndarray, factor: float) -> np.ndarray:
    """Apply multiplicative Jensen calibration in (1 + Q) space and enforce Q >= 0."""
    return np.maximum((1.0 + q_hat) * float(factor) - 1.0, 0.0)


def eval_phys_arrays(q_pred: np.ndarray, q_true: np.ndarray) -> dict[str, float]:
    q_pred = np.asarray(q_pred, dtype=np.float64).reshape(-1, 24)
    q_true = np.asarray(q_true, dtype=np.float64).reshape(-1, 24)
    diff = q_true - q_pred
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    mae = float(np.mean(np.abs(diff)))
    nse = float(1.0 - np.sum(np.square(diff)) / np.sum(np.square(q_true - q_true.mean())))
    r2 = float(np.corrcoef(q_true.ravel(), q_pred.ravel())[0, 1] ** 2)
    rsr = float(rmse / np.std(q_true))
    b = bias_metrics(q_pred, q_true)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "NSE": nse,
        "R2": r2,
        "RSR": rsr,
        "Pbias": float(b["Pbias"]),
        "MPE": float(b["MPE"]),
        "abs_Pbias": abs(float(b["Pbias"])),
        "abs_MPE": abs(float(b["MPE"])),
    }


def train_loop(
    model: ConstrainedE2EFlation,
    loaders: tuple,
    ckpt_path: Path,
    loss_csv: Path,
    device: torch.device,
    epochs: int,
    patience: int,
    lr: float,
    lr_patience: int,
) -> int:
    """Run two-pass Adam + ReduceLROnPlateau training with pure validation-MSE early stopping."""
    train_loader, val_loader, _, _ = loaders
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=lr_patience)
    best_val, best_epoch, stalled = float("inf"), 0, 0
    history = []

    for ep in range(epochs):
        first_loss = run_epoch(train_loader, model, device, optimizer)
        tr_loss = run_epoch(train_loader, model, device, optimizer)
        val_loss = run_epoch(val_loader, model, device, None)
        if not np.isfinite([tr_loss, val_loss]).all():
            raise ValueError(f"Training produced nonfinite loss at epoch {ep}")

        history.append(
            dict(epoch=ep, first_pass_loss=first_loss, train_loss=tr_loss, val_loss=val_loss)
        )
        pd.DataFrame(history).to_csv(loss_csv, index=False)

        if ep == 0 or val_loss < best_val:
            best_val, best_epoch, stalled = val_loss, ep, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stalled += 1
        if stalled >= patience:
            break
        scheduler.step(val_loss)

    return best_epoch


def train_and_calibrate_site_seed(
    site: int,
    seed: int,
    device: torch.device,
    output_dir: Path,
    epochs: int,
    patience: int,
    lr: float,
    lr_patience: int,
    batch_size: int,
    skip_existing: bool = False,
    variant: str = "full",
    implementation: str | None = None,
) -> dict:
    run_dir = variant_dir(output_dir, variant) / f"site_{site}" / f"seed_{seed}"
    ckpt_path = run_dir / "best_model.pth"
    loss_csv = run_dir / "loss.csv"
    metrics_csv = run_dir / "metrics.csv"
    if skip_existing and metrics_csv.is_file() and ckpt_path.is_file():
        existing = checkpoint_implementation(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        requested = implementation if implementation is not None else os.environ.get(
            "FLATION_MODEL_IMPLEMENTATION", "legacy"
        )
        if existing != requested:
            raise ValueError(
                f"{ckpt_path} uses {existing}, requested {requested}. Use a new --output-dir."
            )
        print(f"[SKIP] {variant} | Site {site} | Seed {seed}", flush=True)
        return {**pd.read_csv(metrics_csv).iloc[0].to_dict(), "variant": variant}

    seed_everything(seed)
    data_path = ROOT / "data" / f"WTS{site}_1.csv"
    loaders = prepare_data(str(data_path), seed, scaling="train", batch_size=batch_size)
    next(iter(loaders[0]))
    train_loader, _, test_loader, q_scaler = loaders

    model = ConstrainedE2EFlation(
        build_base_model(device, variant, implementation),
        zero_flow_floor=strict_zero_floor(q_scaler),
    ).to(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_epoch = train_loop(
        model=model,
        loaders=loaders,
        ckpt_path=ckpt_path,
        loss_csv=loss_csv,
        device=device,
        epochs=epochs,
        patience=patience,
        lr=lr,
        lr_patience=lr_patience,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)

    factor, delta2 = compute_train_jensen_factor(train_loader, model, q_scaler, device)
    (run_dir / "jensen_calibration.json").write_text(
        json.dumps(
            {
                "site": site,
                "seed": seed,
                "variant": variant,
                "calibration_split": "train",
                "sigma": float(q_scaler.scale_[0]),
                "train_residual_var": delta2,
                "jensen_factor": factor,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    pred_std, targ_std = predict_loader(test_loader, model, device)
    truth = inv_phys(targ_std, q_scaler)
    forecast = apply_jensen_postproc(inv_phys(pred_std, q_scaler), factor)
    elapsed = round(time.time() - t0, 1)

    metrics = eval_phys_arrays(forecast, truth)
    rec = dict(
        site=site,
        seed=seed,
        variant=variant,
        best_epoch=best_epoch,
        factor=factor,
        elapsed_s=elapsed,
        neg_count=int(np.count_nonzero(forecast < 0)),
        **metrics,
    )
    columns = [f"Truth_t{i}" for i in range(1, 25)] + [f"Forecast_t{i}" for i in range(1, 25)]
    pd.DataFrame(np.concatenate([truth, forecast], axis=1), columns=columns).to_csv(
        run_dir / "window24.csv", index=False
    )
    pd.DataFrame([rec]).to_csv(metrics_csv, index=False)

    print(
        f"[Train {variant} | Site {site} | Seed {seed} | ep={best_epoch} f={factor:.4f}] ({elapsed}s) | "
        f"MAE={rec['MAE']:.4f} RMSE={rec['RMSE']:.4f} NSE={rec['NSE']:.4f} "
        f"Pbias={rec['Pbias']:+.2f}% MPE={rec['MPE']:+.2f}% neg={rec['neg_count']}",
        flush=True,
    )
    return rec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train s2 (pure MSE) + train-Jensen calibration.")
    parser.add_argument("--sites", type=int, nargs="+", default=list(SITES), choices=SITES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024], choices=SEEDS)
    parser.add_argument("--variants", nargs="+", default=["full"], choices=VARIANTS)
    parser.add_argument(
        "--implementation",
        default="target-query",
        choices=MODEL_IMPLEMENTATIONS,
        help="Backbone implementation (default: target-query)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "train_runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected_device if args.device == "auto" else args.device)
    torch.set_num_threads(4)

    records = []
    for variant in dict.fromkeys(args.variants):
        for site in args.sites:
            for seed in args.seeds:
                records.append(
                    train_and_calibrate_site_seed(
                        site=site,
                        seed=seed,
                        device=device,
                        output_dir=output_dir,
                        epochs=args.epochs,
                        patience=args.patience,
                        lr=args.lr,
                        lr_patience=args.lr_patience,
                        batch_size=args.batch_size,
                        skip_existing=args.skip_existing,
                        variant=variant,
                        implementation=args.implementation,
                    )
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "summary.csv", index=False)
    print("\n=== Pooled Mean (s2 + train-Jensen) ===")
    metrics = ["factor", "MAE", "RMSE", "NSE", "R2", "RSR", "abs_Pbias", "abs_MPE", "neg_count"]
    print(df.groupby("variant", sort=False)[metrics].mean().round(4).to_string())


if __name__ == "__main__":
    main()

"""Evaluate Flation (target-query + train-Jensen) on all 5 watershed datasets.

Provided checkpoints use seed 2024. Pass --mode train to retrain with train.py and then evaluate.

Usage:
    python reproduce_main_results.py                  # Evaluate checkpoints (both raw & train-Jensen)
    python reproduce_main_results.py --jensen train   # Evaluate train-Jensen calibrated metrics only
    python reproduce_main_results.py --mode train     # Train from scratch with seed 2024 and evaluate
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import prepare_data
from src.metrics import METRICS
from src.model import MODEL_IMPLEMENTATIONS, checkpoint_implementation
from train import (
    SITES,
    ConstrainedE2EFlation,
    apply_jensen_postproc,
    build_base_model,
    compute_train_jensen_factor,
    eval_phys_arrays,
    inv_phys,
    predict_loader,
    seed_everything,
    strict_zero_floor,
    train_loop,
)

DEFAULT_SEED = 2024


def run_site(
    site: int,
    seed: int,
    mode: str,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
    jensen_modes: tuple[str, ...],
) -> list[dict]:
    seed_everything(seed)
    data_path = ROOT / "data" / f"WTS{site}_1.csv"
    loaders = prepare_data(str(data_path), seed, scaling="train", batch_size=args.batch_size)
    next(iter(loaders[0]))
    train_loader, _, test_loader, q_scaler = loaders

    ckpt_path = ROOT / "checkpoints" / f"site_{site}" / f"seed_{seed}" / "best_model.pth"

    t0 = time.time()
    best_epoch = -1
    if mode == "evaluate":
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        impl = checkpoint_implementation(state_dict)
        model = ConstrainedE2EFlation(
            build_base_model(device, variant="full", implementation=impl),
            zero_flow_floor=strict_zero_floor(q_scaler),
        ).to(device)
        model.load_state_dict(state_dict, strict=True)
    else:
        run_dir = output_dir / f"site_{site}" / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        trained_ckpt = run_dir / "best_model.pth"
        model = ConstrainedE2EFlation(
            build_base_model(device, variant="full", implementation=args.implementation),
            zero_flow_floor=strict_zero_floor(q_scaler),
        ).to(device)
        best_epoch = train_loop(
            model=model,
            loaders=loaders,
            ckpt_path=trained_ckpt,
            loss_csv=run_dir / "loss.csv",
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            lr_patience=args.lr_patience,
        )
        model.load_state_dict(torch.load(trained_ckpt, map_location=device, weights_only=True), strict=True)

    train_factor = 1.0
    if "train" in jensen_modes:
        train_factor, _ = compute_train_jensen_factor(train_loader, model, q_scaler, device)

    pred_std, targ_std = predict_loader(test_loader, model, device)
    truth = inv_phys(targ_std, q_scaler)
    raw_forecast = inv_phys(pred_std, q_scaler)
    elapsed = round(time.time() - t0, 1)

    records = []
    for jensen in jensen_modes:
        factor = train_factor if jensen == "train" else 1.0
        forecast = apply_jensen_postproc(raw_forecast, factor) if jensen == "train" else raw_forecast
        metrics = eval_phys_arrays(forecast, truth)
        neg_count = int(np.count_nonzero(forecast < 0))
        rec = dict(
            site=site,
            seed=seed,
            jensen=jensen,
            factor=float(factor),
            best_epoch=best_epoch,
            elapsed_s=elapsed,
            neg_count=neg_count,
            min_forecast=float(np.min(forecast)),
            **{k: metrics[k] for k in METRICS},
        )
        records.append(rec)

        if mode != "evaluate":
            out_sub = run_dir if jensen == "train" else run_dir / "raw"
            out_sub.mkdir(parents=True, exist_ok=True)
            columns = [f"Truth_t{i}" for i in range(1, 25)] + [f"Forecast_t{i}" for i in range(1, 25)]
            pd.DataFrame(np.concatenate([truth, forecast], axis=1), columns=columns).to_csv(
                out_sub / "window24.csv", index=False
            )
            pd.DataFrame([rec]).to_csv(out_sub / "metrics.csv", index=False)

        print(
            f"[Site {site} | Seed {seed} | jensen={jensen} (f={factor:.6f})] ({elapsed}s) | "
            f"MAE={rec['MAE']:.4f}  RMSE={rec['RMSE']:.4f}  NSE={rec['NSE']:.4f}  "
            f"R2={rec['R2']:.4f}  RSR={rec['RSR']:.4f}  MPE={rec['MPE']:+.2f}%  neg={neg_count}",
            flush=True,
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Flation (target-query + train-Jensen) on the 5 watershed datasets using seed 2024."
    )
    parser.add_argument(
        "--mode",
        choices=["evaluate", "train"],
        default="evaluate",
        help="'evaluate' loads the provided seed-2024 checkpoints (default); 'train' retrains from scratch.",
    )
    parser.add_argument(
        "--jensen",
        choices=["both", "train", "none"],
        default="both",
        help="'both' reports raw (Tables 2-3) and train-Jensen (default); 'train' or 'none' for a single mode.",
    )
    parser.add_argument(
        "--implementation",
        default="target-query",
        choices=MODEL_IMPLEMENTATIONS,
        help="Backbone implementation used when --mode train (default: target-query).",
    )
    parser.add_argument(
        "--sites",
        type=int,
        nargs="+",
        default=list(SITES),
        choices=list(SITES),
        help="Subset of watershed sites to run (default: all 5 sites).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if args.mode != "evaluate":
        output_dir.mkdir(parents=True, exist_ok=True)

    jensen_modes = ("none", "train") if args.jensen == "both" else (args.jensen,)
    selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected_device if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    print(f"Running mode={args.mode} jensen={args.jensen} on device={device}", flush=True)

    records = []
    for site in args.sites:
        records.extend(run_site(site, DEFAULT_SEED, args.mode, device, args, output_dir, jensen_modes))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cols = ["site", "seed", "jensen", "factor"] + METRICS + ["neg_count", "min_forecast"]
    summary_df = pd.DataFrame(records)[cols]

    print("\n=== Main Results Summary ===")
    print(summary_df.to_string(index=False))
    if args.mode != "evaluate":
        summary_path = output_dir / "main_results_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved summary to: {summary_path}")

    ref_path = ROOT / "reference" / "expected_main_results.csv"
    if args.mode == "evaluate" and ref_path.is_file():
        ref_df = pd.read_csv(ref_path)
        merged = summary_df.merge(ref_df, on=["site", "seed", "jensen"], suffixes=("_got", "_ref"))
        max_diff = max(
            float((merged[f"{m}_got"] - merged[f"{m}_ref"]).abs().max()) for m in METRICS
        )
        print(f"\nMax absolute metric difference vs reference: {max_diff:.3e}")


if __name__ == "__main__":
    main()

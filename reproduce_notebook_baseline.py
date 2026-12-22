"""Reproduce pure ResLSTM-SA-h64 (46,772 params) within the author's train.ipynb Optuna LR space."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import (
    LABELS, classification_metrics, load_features, run_fold,
    run_seed, save_json, split_indices, summarize_runs,
)


# Exact Optuna search space in paper_source/ResLSTM-SER-main/train.ipynb Cell 32:
#   lr in [1e-5, 3e-2], batch_size in {4,8,16,32,64}, dropout in [0.02, 0.50],
#   wd = 1.6e-3 (published in results_ResLSTM_H64_UAR_stat.txt), T_0 in {1,2,3,5,10}.
NOTEBOOK_PRESETS = {
    "nb_lr8e3_b32": dict(lr=8e-3, batch_size=32, dropout=0.30, weight_decay=0.0016, restart_period=10),
    "nb_lr1.2e2_b32": dict(lr=1.2e-2, batch_size=32, dropout=0.35, weight_decay=0.0016, restart_period=10),
    "nb_lr5e3_b32": dict(lr=5e-3, batch_size=32, dropout=0.25, weight_decay=0.0016, restart_period=10),
    "nb_lr8e3_b64": dict(lr=8e-3, batch_size=64, dropout=0.25, weight_decay=0.0016, restart_period=10),
    "nb_lr3e3_b32": dict(lr=3e-3, batch_size=32, dropout=0.25, weight_decay=0.0016, restart_period=10),
}


def screen_folds(args, device, features, output: Path):
    selections = []
    for fold in range(1, 6):
        training, validation, _ = split_indices(features[3], fold - 1)
        completed = output / "screen" / f"fold_{fold}" / "selection.json"
        if completed.exists():
            selections.append(json.loads(completed.read_text(encoding="utf-8")))
            continue
        trials = []
        for preset, settings in NOTEBOOK_PRESETS.items():
            trial = argparse.Namespace(**(vars(args) | settings | {
                "epochs": args.screen_epochs, "no_checkpoints": True, "log_every": args.screen_epochs,
            }))
            run_dir = completed.parent / preset
            run_dir.mkdir(parents=True, exist_ok=True)
            _, _, score = run_fold(trial, device, features, args.screen_seed, fold,
                                   training, validation, None, run_dir)
            trials.append({"preset": preset, "settings": settings, **score})
        winning = max(trials, key=lambda item: item["best_validation_uar"])
        record = {
            "fold": fold, "selection_metric": "validation_uar",
            "selected": winning["preset"], "selected_settings": winning["settings"],
            "trials": trials,
        }
        save_json(completed, record)
        print(f"Fold {fold} selected {winning['preset']} (val_uar={winning['best_validation_uar']:.4f})", flush=True)
        selections.append(record)
    save_json(output / "validation_selection.json", selections)
    return {item["fold"]: item["selected_settings"] for item in selections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline_notebook_lr"))
    parser.add_argument("--screen-epochs", type=int, default=45)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--screen-seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 142, 242])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for notebook-range baseline reproduction")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    args.model = "baseline"
    args.normalization = "fold"
    args.rnn_implementation = "dense"
    args.amp = False
    args.patience = 0
    args.balance = 0.0
    args.prosody_width = 24
    args.no_checkpoints = False
    args.log_every = 50

    features = load_features(args.features, False)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        actual_device=str(device), gpu=torch.cuda.get_device_name(0),
        labels=list(LABELS), torch_version=torch.__version__,
        candidate_settings=NOTEBOOK_PRESETS,
    )
    save_json(args.output / "config.json", config)

    fold_settings = screen_folds(args, device, features, args.output)
    completed_runs = []
    for seed in args.seeds:
        metrics_file = args.output / f"seed_{seed}" / "metrics.json"
        if metrics_file.exists():
            completed_runs.append(json.loads(metrics_file.read_text(encoding="utf-8")))
        else:
            completed_runs.append(run_seed(args, device, features, seed, args.output, fold_settings))
    summarize_runs("baseline_notebook_lr", completed_runs, args.output)


if __name__ == "__main__":
    main()

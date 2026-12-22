"""Screen paper-range ResLSTM-SA-h64 recipes on the official validation speakers."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from train import LABELS, load_features, run_fold, run_seed, save_json, split_indices, summarize_runs


PRESETS = {
    "published_range_32": dict(lr=2e-4, batch_size=32, dropout=0.20, weight_decay=0.0016, restart_period=10),
    "published_range_16": dict(lr=2e-4, batch_size=16, dropout=0.35, weight_decay=0.0016, restart_period=10),
    "published_range_8": dict(lr=2e-4, batch_size=8, dropout=0.40, weight_decay=0.0016, restart_period=10),
    "short_restarts_8": dict(lr=2e-4, batch_size=8, dropout=0.15, weight_decay=0.0016, restart_period=5),
    "lower_lr_8": dict(lr=1e-4, batch_size=8, dropout=0.25, weight_decay=0.0016, restart_period=10),
    "lower_decay_16": dict(lr=2e-4, batch_size=16, dropout=0.40, weight_decay=0.0004, restart_period=10),
}


def screen(args, device, features, output):
    selections = []
    for fold in range(1, 6):
        training, validation, _ = split_indices(features[3], fold - 1)
        trials = []
        completed = output / "screen" / f"fold_{fold}" / "selection.json"
        if completed.exists():
            selections.append(json.loads(completed.read_text(encoding="utf-8")))
            continue
        for preset in args.presets:
            settings = PRESETS[preset]
            trial = argparse.Namespace(**(vars(args) | settings | {
                "epochs": args.screen_epochs, "no_checkpoints": True, "log_every": args.screen_epochs,
            }))
            run_dir = completed.parent / preset
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"Screen fold {fold} {preset}", flush=True)
            _, _, score = run_fold(trial, device, features, args.screen_seed, fold, training,
                                   validation, None, run_dir)
            trials.append({"preset": preset, "settings": settings, **score})
        winning = max(trials, key=lambda trial: trial["best_validation_uar"])
        record = {"fold": fold, "selection_metric": "validation_uar", "selected": winning["preset"],
                  "selected_settings": winning["settings"], "trials": trials}
        save_json(completed, record)
        print(f"Fold {fold} selected {winning['preset']} with "
              f"validation UAR {winning['best_validation_uar']:.4f}", flush=True)
        selections.append(record)
    save_json(output / "validation_selection.json", selections)
    return {item["fold"]: item["selected_settings"] for item in selections}


def reuse_selection(args):
    selections = json.loads(args.selection.read_text(encoding="utf-8"))
    if [item["fold"] for item in selections] != list(range(1, 6)):
        raise ValueError("Expected one saved validation decision per official fold")
    original = json.loads(args.selection.with_name("config.json").read_text(encoding="utf-8"))
    for key in ("features", "screen_epochs", "screen_seed", "rnn_implementation", "normalization"):
        if str(original[key]) != str(getattr(args, key)):
            raise ValueError(f"Validation run uses a different {key}")
    for item in selections:
        winning = max(item["trials"], key=lambda trial: trial["best_validation_uar"])
        if item["selection_metric"] != "validation_uar" or item["selected"] != winning["preset"]:
            raise ValueError(f"Validation selection for fold {item['fold']} is inconsistent")
        if item["selected_settings"] != PRESETS[winning["preset"]]:
            raise ValueError(f"Unexpected settings for fold {item['fold']}")
    save_json(args.output / "validation_selection.json", selections)
    return {item["fold"]: item["selected_settings"] for item in selections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline_reproduction"))
    parser.add_argument("--screen-epochs", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--screen-seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS), default=list(PRESETS))
    parser.add_argument("--rnn-implementation", choices=("dense", "packed"), default="dense")
    parser.add_argument("--selection", type=Path, help="Train new seeds from a completed validation selection.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run with identical options.")
    args = parser.parse_args()
    if not 0 < args.screen_epochs <= args.epochs or not args.seeds or len(set(args.presets)) != len(args.presets):
        parser.error("invalid epoch budget, seeds, or repeated presets")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed <= 2**32 - 401
                                                   for seed in (args.screen_seed, *args.seeds)):
        parser.error("seeds must be distinct integers from 0 through 2**32 - 401")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this reproduction run")

    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    args.model = "baseline"
    args.normalization = "fold"
    args.amp = True
    args.patience = 0
    args.balance = 0
    args.prosody_width = 24
    args.no_checkpoints = False
    args.log_every = 20
    features = load_features(args.features, False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "resume" and not (key == "selection" and value is None)}
    config.update(actual_device=str(device), gpu=torch.cuda.get_device_name(0), labels=list(LABELS),
                  torch_version=torch.__version__, candidate_settings=PRESETS)
    if args.selection is not None:
        config["selection_sha256"] = hashlib.sha256(args.selection.read_bytes()).hexdigest()
    config_path = args.output / "config.json"
    if args.resume:
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Run options changed. Choose a new output directory instead.")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save_json(config_path, config)
    fold_settings = (screen(args, device, features, args.output) if args.selection is None
                     else reuse_selection(args))
    completed_runs = []
    for seed in args.seeds:
        result_file = args.output / f"seed_{seed}" / "metrics.json"
        if result_file.exists():
            completed_runs.append(json.loads(result_file.read_text(encoding="utf-8")))
        else:
            completed_runs.append(run_seed(args, device, features, seed, args.output, fold_settings))
    summarize_runs("baseline_validation_search", completed_runs, args.output)


if __name__ == "__main__":
    main()

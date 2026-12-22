"""Measure the effect of changing only the initial learning rate of ResLSTM-SA-h64."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from train import classification_metrics, load_features, run_seed, save_json, split_indices
from train_gated_fusion import speaker_bootstrap


ARCHIVE = Path("runs/baseline_notebook_lr")
SEEDS = (42, 142, 242)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/baseline_lr_matched"))
    args = parser.parse_args()
    features_path = Path("features.npz")
    features = load_features(features_path, False)
    _, _, labels, actors, names, _ = features
    archived_config = read(ARCHIVE / "config.json")
    selection = ARCHIVE / "validation_selection.json"
    high = {row["fold"]: row["selected_settings"] for row in read(selection)}
    low = {fold: settings | {"lr": 0.0002} for fold, settings in high.items()}
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = argparse.Namespace(**archived_config)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", {
        "settings": {"reference": high, "matched_low_lr": low},
        "seeds": SEEDS,
        "reference_archive": str(ARCHIVE),
        "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "epochs": config.epochs, "normalization": config.normalization,
        "rnn_implementation": config.rnn_implementation, "amp": config.amp,
        "device": str(device), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    })
    control = args.output / "matched_low_lr"
    control.mkdir()
    for seed in SEEDS:
        run_seed(config, device, features, seed, control, low)
    replay = args.output / "reference_replay"
    replay.mkdir()
    run_seed(config, device, features, SEEDS[0], replay, high)

    result = {"by_seed": [], "folds": []}
    predicted = {"matched_low_lr": [], "reference": []}
    for seed in SEEDS:
        row = {"seed": seed}
        for key, source in (("matched_low_lr", control), ("reference", ARCHIVE)):
            path = source / f"seed_{seed}"
            with np.load(path / "predictions.npz", allow_pickle=False) as arr:
                np.testing.assert_array_equal(arr["names"], names)
                np.testing.assert_array_equal(arr["actor"], actors)
                np.testing.assert_array_equal(arr["y"], labels)
                prediction = arr["test_probabilities"].argmax(axis=1)
                np.testing.assert_array_equal(arr["pred"], prediction)
                predicted[key].append(prediction)
            row[key] = classification_metrics(labels, prediction)["uar"]
            assert abs(row[key] - read(path / "metrics.json")["uar"]) < 1e-12
        result["by_seed"].append(row)
    for fold in range(5):
        _, _, te = split_indices(actors, fold)
        result["folds"].append({"fold": fold + 1, **{
            key: [classification_metrics(labels[te], pred[te])["uar"] for pred in predictions]
            for key, predictions in predicted.items()
        }})
    first = f"seed_{SEEDS[0]}/predictions.npz"
    with np.load(replay / first) as actual, np.load(ARCHIVE / first) as archived:
        result["reference_replay_seed_42"] = {
            "max_test_prob_diff": float(np.max(np.abs(actual["test_probabilities"] - archived["test_probabilities"]))),
            "max_val_prob_diff": float(np.nanmax(np.abs(actual["validation_probabilities"] - archived["validation_probabilities"]))),
            "changed_test_classes": int(np.count_nonzero(actual["pred"] != archived["pred"])),
        }
    result["means"] = {key: mean(row[key] for row in result["by_seed"]) for key in predicted}
    result["paired_actor_bootstrap"] = speaker_bootstrap(
        labels, actors, predicted["matched_low_lr"], predicted["reference"],
    )
    save_json(args.output / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

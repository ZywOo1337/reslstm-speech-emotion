"""Recompute the public-model comparison and assemble the CUDA controls."""

import argparse
from pathlib import Path
import re
from statistics import mean, pstdev

import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch

from diagnose_baseline_lr import ARCHIVE, SEEDS, read
from replay_author_notebook import SOURCE
from train import load_features, save_json, split_indices


def check_run(folder, lengths, labels, actors, names):
    metrics = read(folder / "metrics.json")
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        for key, reference in (("names", names), ("labels", labels), ("actors", actors)):
            np.testing.assert_array_equal(data[key], reference)
        probabilities = data["oof"]
    assert probabilities.shape == (len(lengths), 8)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    expected = probabilities.argmax(axis=1)
    oof = float(balanced_accuracy_score(labels, expected))
    scores = []
    for fold in range(5):
        _, _, ids = split_indices(actors, fold)
        scores.append(float(balanced_accuracy_score(labels[ids], expected[ids])))
    np.testing.assert_allclose(scores, [r["uar"] for r in metrics["folds"]], rtol=0, atol=1e-12)
    assert abs(oof - metrics["uar"]) < 1e-12
    return {
        "uar": oof, "fold_uar": scores, "equal_fold_uar": mean(scores),
        "accuracy": float((labels == expected).mean()),
        "training_seconds": metrics["training_seconds"],
        "cpu_replay": read(folder / "cpu_replay.json"),
    }


def check_validation_overlap(labels, actors, names):
    rows = []
    for seed in SEEDS:
        with np.load(ARCHIVE / f"seed_{seed}/predictions.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["names"], names)
            np.testing.assert_array_equal(data["y"], labels)
            np.testing.assert_array_equal(data["actor"], actors)
            probabilities = data["validation_probabilities"]
            test = data["test_probabilities"].argmax(axis=1)
        valid = np.isfinite(probabilities).all(axis=2)
        counts = valid.sum(axis=0)
        ids = np.flatnonzero(counts)
        assert len(ids) == 600 and np.max(counts) == 1 and len(np.unique(actors[ids])) == 10
        source = valid[:, ids].argmax(axis=0)
        validation = probabilities[source, ids].argmax(axis=1)
        rows.append({"seed": seed, "n": len(ids), "validation": float(balanced_accuracy_score(labels[ids], validation)),
                     "same_actor_test": float(balanced_accuracy_score(labels[ids], test[ids])),
                     "all_actor_test": float(balanced_accuracy_score(labels, test))})
    return {"by_seed": rows, "mean": {key: mean(row[key] for row in rows)
                                     for key in ("validation", "same_actor_test", "all_actor_test")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, default=Path("runs/notebook_gap"))
    parser.add_argument("--module-run", type=Path, default=Path("runs/author_notebook_module"))
    parser.add_argument("--collapsed-run", type=Path, default=Path("runs/author_notebook_module_collapsed"))
    args = parser.parse_args()
    _, lengths, labels, actors, names, _ = load_features(Path("features.npz"), False)
    baseline = Path("runs/author_notebook_replay")
    recorded = read(baseline / "config.json")
    for folder in (args.module_run, args.collapsed_run):
        config = read(folder / "config.json")
        for field in ("notebook_sha256", "cells_sha256", "selection_sha256", "fold_settings",
                      "epochs", "device", "torch", "input"):
            assert config[field] == recorded[field], field
        for name in ("global_mean", "global_std"):
            np.testing.assert_array_equal(np.load(baseline / f"normalized_cache/{name}.npy"),
                                          np.load(folder / f"normalized_cache/{name}.npy"))
    historical = SOURCE.parent / "results/results_ResLSTM_H64_UAR_stat.txt"
    rows = re.findall(r"^\| Res_LSTM_MV-Att_OPTUNA_num1_H64_8_classes\s+\|\s+46,772\s+\|\s+(0\.\d+)\s+\|\s+1\.6e-03", historical.read_text(encoding="utf-8"), re.M)
    assert len(rows) == 10
    values = list(map(float, rows))
    assert round(mean(values), 4) == 0.6232 and round(pstdev(values), 4) == 0.0119 and max(values) == 0.6517
    audit = {key: read(args.controls / f"{key}.json") for key in ("protocol", "projection", "selection")}
    audit["historical"] = {"published_uar": 0.6232, "logged_scores": values,
                           "logged_mean": mean(values), "logged_population_sd": pstdev(values)}
    audit["native"] = {name: check_run(folder, lengths, labels, actors, names) for name, folder in
                       (("notebook", baseline), ("module", args.module_run), ("collapsed", args.collapsed_run))}
    differences = {"lstm1.weight_ih_l0": 0, "lstm2.weight_ih_l0": 0}
    for fold in range(1, 6):
        path = f"fold_{fold}_initial.pt"
        notebook_state = torch.load(baseline / path, map_location="cpu", weights_only=True)
        module_state = torch.load(args.module_run / path, map_location="cpu", weights_only=True)
        for name in differences:
            differences[name] += int(not torch.equal(notebook_state[name], module_state[name]))
    audit["native"]["different_initial_lstm_input_matrices"] = differences
    audit["same_recordings"] = check_validation_overlap(labels, actors, names)
    audit["config"] = read(args.controls / "config.json")
    save_json(args.controls / "audit.json", audit)
    print("Independently verified the three native runs and the author's ten logged scores.")


if __name__ == "__main__":
    main()

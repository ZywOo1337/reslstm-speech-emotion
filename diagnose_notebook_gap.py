"""Controlled CUDA experiments for the public ResLSTM-SA baseline."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from diagnose_baseline_lr import ARCHIVE, SEEDS, read
from reproduce_notebook_baseline import NOTEBOOK_PRESETS
from train import ResLSTM, classification_metrics, load_features, run_seed, save_json, split_indices
from train_gated_fusion import speaker_bootstrap


PROTOCOLS = {"fold_amp": ("fold", True), "global_fp32": ("global", False), "global_amp": ("global", True)}
BASE = NOTEBOOK_PRESETS["nb_lr8e3_b32"]
CANDIDATES = NOTEBOOK_PRESETS | {
    "batch16": BASE | {"batch_size": 16},
    "restart3": BASE | {"restart_period": 3},
    "wd1e4": BASE | {"weight_decay": 0.0001},
}


class AttentionScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, vector):
        return vector * self.scale


def scaled_attention(args):
    model = ResLSTM(dropout=args.dropout, rnn_implementation=args.rnn_implementation)
    parametrize.register_parametrization(model, "attention", AttentionScale())
    assert sum(p.numel() for p in model.parameters()) == 46_773
    return model


def run_case(folder, args, features, seeds, settings, factory=None):
    folder.mkdir(exist_ok=True)
    for seed in seeds:
        if not (folder / f"seed_{seed}/metrics.json").is_file():
            print(f"{folder.name}, seed {seed}", flush=True)
            run_seed(args, torch.device("cuda"), features, seed, folder, settings, factory)


def predictions(folder, seed, features):
    _, _, labels, actors, names, _ = features
    path = folder / f"seed_{seed}/predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["names"], names)
        np.testing.assert_array_equal(data["actor"], actors)
        np.testing.assert_array_equal(data["y"], labels)
        np.testing.assert_allclose(data["test_probabilities"].sum(axis=1), 1, atol=1e-6)
        scores = data["test_probabilities"].argmax(axis=1)
        np.testing.assert_array_equal(scores, data["pred"])
    val = [row["best_validation_uar"] for row in read(path.parent / "fold_results.json")]
    return scores, val


def run_protocols(out, config, features, settings):
    _, _, labels, actors, _, _ = features
    anchor = predictions(ARCHIVE, 42, features)[0]
    values = {"fold_fp32": anchor}
    for name, (normalization, amp) in PROTOCOLS.items():
        args = argparse.Namespace(**(config | {"normalization": normalization, "amp": amp}))
        run_case(out / name, args, features, (42,), settings)
        values[name] = predictions(out / name, 42, features)[0]
    comparisons = (("fold_fp32", "fold_amp"), ("global_fp32", "global_amp"),
                   ("fold_fp32", "global_fp32"), ("fold_amp", "global_amp"))
    protocol = {
        "uar": {name: classification_metrics(labels, p)["uar"] for name, p in values.items()},
        "contrasts": {f"{a}_to_{b}": speaker_bootstrap(labels, actors, [values[a]], [values[b]]) for a, b in comparisons},
    }
    save_json(out / "protocol.json", protocol)


def run_projection(out, config, features, settings):
    _, _, labels, actors, _, _ = features
    args = argparse.Namespace(**(config | {"model": "baseline_scaled"}))
    for fold_settings in settings.values():
        torch.manual_seed(42)
        base = ResLSTM(dropout=fold_settings["dropout"])
        torch.manual_seed(42)
        scale = scaled_attention(argparse.Namespace(**(vars(args) | fold_settings)))
        for name, value in base.state_dict().items():
            torch.testing.assert_close(value, scale.state_dict()[name if name != "attention" else
                                                                "parametrizations.attention.original"], rtol=0, atol=0)
    run_case(out / "projection", args, features, SEEDS, settings, scaled_attention)
    archive = [predictions(ARCHIVE, seed, features)[0] for seed in SEEDS]
    updated = [predictions(out / "projection", seed, features)[0] for seed in SEEDS]
    save_json(out / "projection.json", {
        "by_seed": [{"seed": seed, "single": classification_metrics(labels, old)["uar"],
                     "scaled": classification_metrics(labels, new)["uar"]}
                    for seed, old, new in zip(SEEDS, archive, updated, strict=True)],
        "contrast": speaker_bootstrap(labels, actors, archive, updated),
        "equal_initial_weights_and_effective_attention": True,
    })


def run_selection(out, config, features):
    _, _, labels, actors, _, _ = features
    screen = out / "candidates"
    screen.mkdir(exist_ok=True)
    args = argparse.Namespace(**(config | {"epochs": 45, "log_every": 45}))
    for name, settings in CANDIDATES.items():
        run_case(screen / name, args, features, (42,), {fold: settings for fold in range(1, 6)})
    candidates = {name: predictions(screen / name, 42, features) for name in CANDIDATES}
    archived = read(ARCHIVE / "validation_selection.json")
    for name in NOTEBOOK_PRESETS:
        expected = [next(t["best_validation_uar"] for t in fold["trials"] if t["preset"] == name) for fold in archived]
        np.testing.assert_array_equal(candidates[name][1], expected)
    validation = {name: mean(values[1]) for name, values in candidates.items()}
    oof = {name: classification_metrics(labels, values[0])["uar"] for name, values in candidates.items()}
    by_val = max(validation, key=validation.get)
    by_oof = max(oof, key=oof.get)
    by_fold = [max(candidates, key=lambda name: candidates[name][1][fold]) for fold in range(5)]
    nested = np.empty_like(labels)
    for fold, name in enumerate(by_fold):
        _, _, test = split_indices(actors, fold)
        nested[test] = candidates[name][0][test]
    save_json(out / "selection.json", {
        "rows": [{"candidate": name, "mean_validation_uar": validation[name], "oof_uar": oof[name]}
                 for name in CANDIDATES],
        "fixed_by_validation": by_val, "fixed_by_oof": by_oof, "selected_by_fold_validation": by_fold,
        "fold_validation_oof_uar": classification_metrics(labels, nested)["uar"],
        "oof_selected_minus_fold_validation": speaker_bootstrap(labels, actors, [nested], [candidates[by_oof][0]]),
        "archived_candidate_validation_scores_matched": 25,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/notebook_gap"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    features = load_features(Path("features.npz"), False)
    config = read(ARCHIVE / "config.json")
    settings = {r["fold"]: r["selected_settings"] for r in read(ARCHIVE / "validation_selection.json")}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "device": "cuda",
            "anchor": str(ARCHIVE), "attention_epochs": config["epochs"], "protocol_epochs": config["epochs"],
            "attention_seeds": SEEDS, "protocol_seed": 42, "screen_seed": 42, "screen_epochs": 45,
            "settings": settings, "protocols": PROTOCOLS, "selection_candidates": CANDIDATES}
    config_path = out / "config.json"
    if config_path.is_file():
        if read(config_path) != json.loads(json.dumps(plan)):
            raise ValueError(f"Configuration differs from archived run {out}")
    else:
        save_json(config_path, plan)
    run_projection(out, config, features, settings)
    run_protocols(out, config, features, settings)
    run_selection(out, config, features)


if __name__ == "__main__":
    main()

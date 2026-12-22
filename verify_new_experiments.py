"""Independently audit the notebook-LR baseline reproduction and gated multi-layer fusion runs on CPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch

from reproduce_notebook_baseline import NOTEBOOK_PRESETS
from train import LABELS, ResLSTM, classification_metrics, load_features, normalize_features, predict, save_json, split_indices
from train_gated_fusion import (
    GatedResLSTMWavLM, SixLayerWavLM, load_multilayer_data,
    normalize_fold_all, speaker_bootstrap,
)


SEEDS = (42, 142, 242)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_notebook_baseline(root: Path) -> dict:
    run_dir = root / "runs/baseline_notebook_lr"
    x, lengths, y, actors, names, _ = load_features(root / "features.npz", use_prosody=False)
    selections = json.loads((run_dir / "validation_selection.json").read_text(encoding="utf-8"))
    assert [s["fold"] for s in selections] == [1, 2, 3, 4, 5]
    for s in selections:
        best = max(s["trials"], key=lambda item: item["best_validation_uar"])
        assert s["selected"] == best["preset"] and s["selected_settings"] == NOTEBOOK_PRESETS[best["preset"]]

    per_seed = []
    replay_errors = []
    changed_test = 0
    changed_val = 0
    preds_by_seed = []
    for seed in SEEDS:
        sdir = run_dir / f"seed_{seed}"
        pz = np.load(sdir / "predictions.npz", allow_pickle=False)
        assert np.array_equal(pz["names"].astype(str), names)
        saved_test = pz["test_probabilities"]
        saved_val = pz["validation_probabilities"]
        preds_by_seed.append(pz["pred"])
        metrics = classification_metrics(y, saved_test.argmax(axis=1))
        recorded = json.loads((sdir / "metrics.json").read_text(encoding="utf-8"))
        assert abs(metrics["uar"] - recorded["uar"]) < 1e-12
        per_seed.append({"seed": seed, **metrics})

        for fold in range(1, 6):
            tr, va, te = split_indices(actors, fold - 1)
            nx, _, norm = normalize_features(x, lengths, None, tr, global_normalization=False)
            ckpt = torch.load(sdir / f"fold_{fold}_checkpoint.pt", map_location="cpu", weights_only=False)
            assert ckpt["normalizer"] == norm
            fold_bs = NOTEBOOK_PRESETS[selections[fold - 1]["selected"]]["batch_size"]
            model = ResLSTM(dropout=ckpt["dropout"], masked=False, rnn_implementation=ckpt["rnn_implementation"])
            assert sum(p.numel() for p in model.parameters()) == 46_772
            model.load_state_dict(ckpt["state_dict"], strict=True)
            tx = torch.from_numpy(nx)
            tl = torch.from_numpy(lengths)
            cpu_val = predict(model, (tx, tl, None), torch.from_numpy(va), fold_bs)
            cpu_test = predict(model, (tx, tl, None), torch.from_numpy(te), fold_bs)
            err_v = float(np.max(np.abs(cpu_val - saved_val[fold - 1, va])))
            err_t = float(np.max(np.abs(cpu_test - saved_test[te])))
            assert err_v < 5e-3 and err_t < 5e-3
            changed_val += int(np.sum(cpu_val.argmax(axis=1) != saved_val[fold - 1, va].argmax(axis=1)))
            changed_test += int(np.sum(cpu_test.argmax(axis=1) != saved_test[te].argmax(axis=1)))
            replay_errors.append({"seed": seed, "fold": fold, "val_max_err": err_v, "test_max_err": err_t})

    old_base_preds = [
        np.load(root / ("runs/baseline_reproduction" if s == 42 else "runs/baseline_reproduction_confirmed") / f"seed_{s}/predictions.npz")["pred"]
        for s in SEEDS
    ]
    uars = [r["uar"] for r in per_seed]
    accs = [r["accuracy"] for r in per_seed]
    f1s = [r["macro_f1"] for r in per_seed]
    fold_uar = []
    for fold_idx in range(5):
        _, _, te = split_indices(actors, fold_idx)
        fold_uar.append(float(mean(classification_metrics(y[te], p[te])["uar"] for p in preds_by_seed)))

    return {
        "parameters": 46772,
        "uar_mean": float(mean(uars)),
        "uar_std": float(pstdev(uars)),
        "uar_max": float(max(uars)),
        "accuracy_mean": float(mean(accs)),
        "macro_f1_mean": float(mean(f1s)),
        "fold_uar": fold_uar,
        "per_seed": per_seed,
        "selected_presets": {str(s["fold"]): s["selected"] for s in selections},
        "validation_grid": [
            {
                "fold": s["fold"],
                "selected": s["selected"],
                "scores": {t["preset"]: t["best_validation_uar"] for t in s["trials"]},
            }
            for s in selections
        ],
        "cpu_replay": {
            "checkpoints_verified": 15,
            "max_test_prob_diff": float(max(r["test_max_err"] for r in replay_errors)),
            "max_val_prob_diff": float(max(r["val_max_err"] for r in replay_errors)),
            "changed_test_argmax": changed_test,
            "changed_val_argmax": changed_val,
        },
        "vs_old_tuned_baseline": speaker_bootstrap(y, actors, old_base_preds, preds_by_seed),
    }


def audit_gated_models(root: Path) -> dict:
    data = load_multilayer_data(root / "features.npz", root / "ssl_features.npz")
    x, lengths, y, actors, names, prosody, ssl_layers = data
    out = {}

    for label, folder_name, mode in (
        ("wavlm_6layer_control", "runs/wavlm_6layer_control", "wavlm6_only"),
        ("gated_reslstm_wavlm", "runs/gated_reslstm_wavlm", "gated_dual"),
    ):
        run_dir = root / folder_name
        per_seed = []
        preds_by_seed = []
        all_layer_weights = []
        gate_by_emotion = np.zeros(len(LABELS), dtype=np.float64)
        replay_test_err = 0.0
        replay_val_err = 0.0
        changed_test = 0
        changed_val = 0
        n_params = 0

        for seed in SEEDS:
            sdir = run_dir / f"seed_{seed}"
            pz = np.load(sdir / "predictions.npz", allow_pickle=False)
            assert np.array_equal(pz["names"].astype(str), names)
            saved_test = pz["test_probabilities"]
            saved_val = pz["validation_probabilities"]
            preds_by_seed.append(pz["pred"])
            metrics = classification_metrics(y, saved_test.argmax(axis=1))
            recorded = json.loads((sdir / "metrics.json").read_text(encoding="utf-8"))
            assert abs(metrics["uar"] - recorded["uar"]) < 1e-12
            per_seed.append({"seed": seed, **metrics})
            all_layer_weights.append(pz["layer_weights"])

            if mode == "gated_dual":
                gates = pz["effective_gate"]
                for cls_idx in range(len(LABELS)):
                    gate_by_emotion[cls_idx] += float(gates[y == cls_idx].mean()) / len(SEEDS)

            for fold in range(1, 6):
                tr, va, te = split_indices(actors, fold - 1)
                nx, npros, nssl, norm, _, _ = normalize_fold_all(x, lengths, prosody, ssl_layers, tr)
                ckpt = torch.load(sdir / f"fold_{fold}_checkpoint.pt", map_location="cpu", weights_only=False)
                assert ckpt["normalizer"] == norm
                if mode == "wavlm6_only":
                    model = SixLayerWavLM(width=ckpt["width"], dropout=ckpt["dropout"])
                else:
                    model = GatedResLSTMWavLM(pros_dim=npros.shape[1], width=ckpt["width"], dropout=ckpt["dropout"])
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                model.load_state_dict(ckpt["state_dict"], strict=True)
                model.eval()
                with torch.inference_mode():
                    ts = torch.from_numpy(nssl)
                    if mode == "wavlm6_only":
                        cpu_val = model(ts[va]).softmax(dim=1).numpy()
                        cpu_test = model(ts[te]).softmax(dim=1).numpy()
                    else:
                        tx = torch.from_numpy(nx)
                        tl = torch.from_numpy(lengths)
                        tp = torch.from_numpy(npros)
                        vmax = int(tl[va].max())
                        tmax = int(tl[te].max())
                        cpu_val = model(tx[va, :vmax], tl[va], tp[va], ts[va])[0].softmax(dim=1).numpy()
                        cpu_test = model(tx[te, :tmax], tl[te], tp[te], ts[te])[0].softmax(dim=1).numpy()
                ev = float(np.max(np.abs(cpu_val - saved_val[fold - 1, va])))
                et = float(np.max(np.abs(cpu_test - saved_test[te])))
                assert ev < 5e-3 and et < 5e-3
                replay_val_err = max(replay_val_err, ev)
                replay_test_err = max(replay_test_err, et)
                changed_val += int(np.sum(cpu_val.argmax(axis=1) != saved_val[fold - 1, va].argmax(axis=1)))
                changed_test += int(np.sum(cpu_test.argmax(axis=1) != saved_test[te].argmax(axis=1)))

        fold_uar = []
        for fold_idx in range(5):
            _, _, te = split_indices(actors, fold_idx)
            fold_uar.append(float(mean(classification_metrics(y[te], p[te])["uar"] for p in preds_by_seed)))
        lw_stack = np.concatenate(all_layer_weights, axis=0)  # (15, 6)
        uars = [r["uar"] for r in per_seed]
        accs = [r["accuracy"] for r in per_seed]
        f1s = [r["macro_f1"] for r in per_seed]
        cm_mean = np.mean([r["confusion_matrix"] for r in per_seed], axis=0).tolist()

        entry = {
            "parameters": n_params,
            "uar_mean": float(mean(uars)),
            "uar_std": float(pstdev(uars)),
            "uar_max": float(max(uars)),
            "accuracy_mean": float(mean(accs)),
            "accuracy_std": float(pstdev(accs)),
            "macro_f1_mean": float(mean(f1s)),
            "macro_f1_std": float(pstdev(f1s)),
            "fold_uar": fold_uar,
            "confusion_mean": cm_mean,
            "layer_weights_mean": lw_stack.mean(axis=0).tolist(),
            "layer_weights_std": lw_stack.std(axis=0).tolist(),
            "per_seed": per_seed,
            "cpu_replay": {
                "checkpoints_verified": 15,
                "max_test_prob_diff": replay_test_err,
                "max_val_prob_diff": replay_val_err,
                "changed_test_argmax": changed_test,
                "changed_val_argmax": changed_val,
            },
        }
        if mode == "gated_dual":
            entry["effective_gate_by_emotion"] = dict(zip(LABELS, gate_by_emotion.tolist()))
        out[label] = entry
    return out


def main():
    root = Path.cwd()
    baseline_audit = audit_notebook_baseline(root)
    gated_audit = audit_gated_models(root)
    ens_audit = json.loads((root / "results/gated_svm_fusion/audit.json").read_text(encoding="utf-8"))

    _, _, y, actors, _, _ = load_features(root / "features.npz", use_prosody=False)
    nb_preds = [np.load(root / f"runs/baseline_notebook_lr/seed_{s}/predictions.npz")["pred"] for s in SEEDS]
    dual_preds = [np.load(root / f"runs/gated_reslstm_wavlm/seed_{s}/predictions.npz")["pred"] for s in SEEDS]

    full_audit = {
        "seeds": list(SEEDS),
        "notebook_lr_baseline": baseline_audit,
        **gated_audit,
        "gated_svm_ensemble": ens_audit,
        "nb_baseline_to_gated_dual": speaker_bootstrap(y, actors, nb_preds, dual_preds),
        "source_sha256": {
            "reproduce_notebook_baseline.py": sha256_file(root / "reproduce_notebook_baseline.py"),
            "train_gated_fusion.py": sha256_file(root / "train_gated_fusion.py"),
            "features.npz": sha256_file(root / "features.npz"),
            "ssl_features.npz": sha256_file(root / "ssl_features.npz"),
        },
    }
    out_path = root / "report_assets/rigor/optimization_audit.json"
    save_json(out_path, full_audit)
    print(f"Verified 45 new CUDA checkpoints on CPU -> {out_path}")
    print(f"  Notebook-LR Baseline ResLSTM-SA-h64 (46,772 params): "
          f"{baseline_audit['uar_mean']*100:.2f}% +/- {baseline_audit['uar_std']*100:.2f}pp "
          f"(max {baseline_audit['uar_max']*100:.2f}%)")
    w6 = gated_audit["wavlm_6layer_control"]
    gd = gated_audit["gated_reslstm_wavlm"]
    print(f"  6-Layer WavLM Control ({w6['parameters']:,} params): "
          f"{w6['uar_mean']*100:.2f}% +/- {w6['uar_std']*100:.2f}pp")
    print(f"  Gated ResLSTM + 6-Layer WavLM ({gd['parameters']:,} params): "
          f"{gd['uar_mean']*100:.2f}% +/- {gd['uar_std']*100:.2f}pp (max {gd['uar_max']*100:.2f}%)")
    print(f"  Gated Dual + SVM Ensemble: "
          f"{ens_audit['gated_svm_ens_uar_mean']*100:.2f}% +/- {ens_audit['gated_svm_ens_uar_std']*100:.2f}pp")


if __name__ == "__main__":
    main()

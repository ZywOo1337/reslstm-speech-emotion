"""Train matched 6-layer adaptive WavLM control and Gated Residual ResLSTM-WavLM fusion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import (
    LABELS, TEST_ACTORS, VAL_ACTORS, batches, classification_metrics,
    load_features, normalize_features, save_json, split_indices, summarize_runs,
)


SSL_LAYERS = ("layer_02", "layer_04", "layer_06", "layer_08", "layer_10", "layer_12")


def load_multilayer_data(acoustic_path: Path, ssl_path: Path):
    x, lengths, y, actors, names, prosody = load_features(acoustic_path, use_prosody=True)
    with np.load(ssl_path, allow_pickle=False) as archive:
        ssl_names = archive["names"].astype(str, copy=False)
        if not np.array_equal(ssl_names, names):
            raise ValueError("Acoustic and WavLM caches must share identical ordered WAV names")
        layers = np.stack([archive[layer].astype(np.float32) for layer in SSL_LAYERS], axis=1)
    if layers.shape != (len(names), 6, 1536) or not np.isfinite(layers).all():
        raise ValueError("Expected (1440, 6, 1536) finite WavLM layer statistics")
    return x, lengths, y, actors, names, prosody, layers


def normalize_fold_all(x, lengths, prosody, ssl_layers, train_idx):
    nx, npros, normalizer = normalize_features(x, lengths, prosody, train_idx, global_normalization=False)
    train_ssl = ssl_layers[train_idx].astype(np.float64)
    ssl_mean = train_ssl.mean(axis=0, keepdims=True)
    ssl_std = np.maximum(train_ssl.std(axis=0, keepdims=True), 1e-6)
    nssl = ((ssl_layers - ssl_mean) / ssl_std).clip(-6.0, 6.0).astype(np.float32)
    normalizer["ssl_mean_sha256"] = hashlib.sha256(np.ascontiguousarray(ssl_mean).tobytes()).hexdigest()
    normalizer["ssl_std_sha256"] = hashlib.sha256(np.ascontiguousarray(ssl_std).tobytes()).hexdigest()
    return nx, npros, nssl, normalizer, ssl_mean.astype(np.float32), ssl_std.astype(np.float32)


class SixLayerWavLM(nn.Module):
    """Learnable 6-layer weighted WavLM pooling with decoupled mean/std projections."""

    def __init__(self, width: int = 64, dropout: float = 0.25):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.tensor([-0.4, -0.1, 0.4, 0.6, 0.4, -0.2]))
        self.mean_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(768, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.std_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(768, width // 2),
            nn.LayerNorm(width // 2),
            nn.SiLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.out_dim = width + width // 2
        self.head = nn.Linear(self.out_dim, len(LABELS))
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode(self, ssl6: torch.Tensor) -> torch.Tensor:
        weights = self.layer_logits.softmax(dim=0)[None, :, None]
        pooled = (ssl6 * weights).sum(dim=1)
        mean_vec = F.normalize(pooled[:, :768], dim=-1) * (768 ** 0.5)
        std_vec = F.normalize(pooled[:, 768:], dim=-1) * (768 ** 0.5)
        return torch.cat((self.mean_proj(mean_vec), self.std_proj(std_vec)), dim=1)

    def forward(self, ssl6: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.encode(ssl6)))


class GatedResLSTMWavLM(nn.Module):
    """Zero-init residual-gated fusion of Masked LayerNorm ResLSTM + Prosody onto SixLayerWavLM."""

    def __init__(self, pros_dim: int = 235, width: int = 64, dropout: float = 0.25):
        super().__init__()
        self.wavlm = SixLayerWavLM(width=width, dropout=dropout)
        dim = self.wavlm.out_dim

        self.lstm1 = nn.LSTM(46, 46, batch_first=True)
        self.ln1 = nn.LayerNorm(46)
        self.lstm2 = nn.LSTM(46, 64, batch_first=True)
        self.att = nn.Linear(64, 1, bias=False)
        for layer in (self.lstm1, self.lstm2):
            nn.init.xavier_normal_(layer.weight_ih_l0)
            nn.init.orthogonal_(layer.weight_hh_l0)
            for bias in (layer.bias_ih_l0, layer.bias_hh_l0):
                nn.init.zeros_(bias)
                with torch.no_grad():
                    bias[layer.hidden_size:2 * layer.hidden_size].fill_(1.0)

        self.pros_proj = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(pros_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
        )
        self.ac_adapter = nn.Sequential(
            nn.LayerNorm(128 + 48),
            nn.Dropout(0.25),
            nn.Linear(128 + 48, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )
        # Context-dependent sigmoid gate * zero-initialized per-channel residual scale
        self.gate_net = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.res_scale = nn.Parameter(torch.zeros(dim))
        self.ac_head = nn.Linear(dim, len(LABELS))
        nn.init.xavier_uniform_(self.ac_head.weight)
        nn.init.zeros_(self.ac_head.bias)

    def encode_acoustic(self, seq: torch.Tensor, lengths: torch.Tensor, pros: torch.Tensor) -> torch.Tensor:
        valid = torch.arange(seq.shape[1], device=seq.device)[None, :] < lengths[:, None]
        r1 = (self.lstm1(seq)[0] + seq).masked_fill(~valid[..., None], 0.0)
        r2 = self.lstm2(self.ln1(r1))[0].masked_fill(~valid[..., None], 0.0)
        scores = self.att(r2).squeeze(-1).masked_fill(~valid, -torch.inf)
        alpha = scores.softmax(dim=1).unsqueeze(-1)
        mu = (alpha * r2).sum(dim=1)
        std = ((alpha * (r2 - mu[:, None, :]).square()).sum(dim=1) + 1e-5).sqrt()
        hp = self.pros_proj(pros)
        return self.ac_adapter(torch.cat((mu, std, hp), dim=1))

    def forward(self, seq: torch.Tensor, lengths: torch.Tensor, pros: torch.Tensor,
                ssl6: torch.Tensor, mod_drop: float = 0.0):
        hw = self.wavlm.encode(ssl6)
        ha = self.encode_acoustic(seq, lengths, pros)
        # Detach hw inside gate & ha inside residual fusion so acoustic noise never corrupts WavLM features,
        # while res_scale + gate_net learn exact complementary acoustic-prosodic injection.
        gate = self.gate_net(torch.cat((hw.detach(), ha.detach()), dim=1))
        if self.training and mod_drop > 0.0:
            keep = (torch.rand(seq.shape[0], 1, device=seq.device) >= mod_drop).float()
            gate = gate * keep
        correction = torch.tanh(self.res_scale)[None, :] * gate * ha
        fused = hw + correction
        logits = self.wavlm.head(self.wavlm.drop(fused))
        wav_logits = self.wavlm.head(self.wavlm.drop(hw))
        ac_logits = self.ac_head(self.wavlm.drop(ha))
        eff_gate = (torch.tanh(self.res_scale).abs()[None, :] * gate).mean(dim=1)
        return logits, wav_logits, ac_logits, eff_gate


@torch.inference_mode()
def evaluate_indices(model, mode, tensors, indices):
    tx, tl, tp, ts = tensors
    model.eval()
    if mode == "wavlm6_only":
        probs = model(ts[indices]).softmax(dim=1).cpu().numpy()
        return probs, None
    mx = int(tl[indices].max())
    logits, _, _, eff_gate = model(tx[indices, :mx], tl[indices], tp[indices], ts[indices])
    return logits.softmax(dim=1).cpu().numpy(), eff_gate.cpu().numpy()


def run_experiment(mode: str, data, seeds, epochs: int, batch_size: int, width: int,
                   dropout: float, output_dir: Path, device: torch.device):
    x, lengths, y, actors, names, prosody, ssl_layers = data
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": mode, "seeds": list(seeds), "epochs": epochs, "batch_size": batch_size,
        "width": width, "dropout": dropout, "ssl_layers": list(SSL_LAYERS),
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
    }
    save_json(output_dir / "config.json", config)

    seed_results = []
    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        oof = np.zeros((len(y), len(LABELS)), dtype=np.float32)
        val_probs = np.full((5, len(y), len(LABELS)), np.nan, dtype=np.float32)
        oof_gates = np.zeros(len(y), dtype=np.float32)
        fold_ids = np.zeros(len(y), dtype=np.int64)
        fold_records = []
        layer_weights_by_fold = []

        for fold in range(1, 6):
            t0 = perf_counter()
            train_idx, val_idx, test_idx = split_indices(actors, fold - 1)
            fold_seed = seed + (fold - 1) * 100
            random.seed(fold_seed)
            np.random.seed(fold_seed)
            torch.manual_seed(fold_seed)
            torch.cuda.manual_seed_all(fold_seed)
            rng = torch.Generator().manual_seed(fold_seed)

            nx, npros, nssl, normalizer, ssl_mean, ssl_std = normalize_fold_all(
                x, lengths, prosody, ssl_layers, train_idx
            )
            tensors = (
                torch.as_tensor(nx, device=device),
                torch.as_tensor(lengths, device=device),
                torch.as_tensor(npros, device=device),
                torch.as_tensor(nssl, device=device),
            )
            tr_t = torch.as_tensor(train_idx, device=device)
            va_t = torch.as_tensor(val_idx, device=device)
            te_t = torch.as_tensor(test_idx, device=device)
            y_t = torch.as_tensor(y, device=device)

            cls_counts = np.bincount(y[train_idx], minlength=len(LABELS))
            cls_w = torch.as_tensor((cls_counts.mean() / cls_counts) ** 0.5, dtype=torch.float32, device=device)
            loss_fn = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.04)

            if mode == "wavlm6_only":
                model = SixLayerWavLM(width=width, dropout=dropout).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1.2e-2)
            else:
                model = GatedResLSTMWavLM(pros_dim=npros.shape[1], width=width, dropout=dropout).to(device)
                wav_params = list(model.wavlm.parameters())
                gate_params = list(model.gate_net.parameters()) + [model.res_scale]
                ac_params = [
                    p for name, p in model.named_parameters()
                    if not name.startswith(("wavlm.", "gate_net.")) and name != "res_scale"
                ]
                optimizer = torch.optim.AdamW([
                    {"params": wav_params, "lr": 8e-4, "weight_decay": 1.2e-2},
                    {"params": gate_params, "lr": 1.5e-3, "weight_decay": 5e-3},
                    {"params": ac_params, "lr": 3.5e-3, "weight_decay": 1.5e-2},
                ])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            best_val_uar, best_epoch, best_state = -1.0, 0, None
            history_path = seed_dir / f"fold_{fold}_history.csv"
            with history_path.open("w", encoding="utf-8", newline="") as hf:
                writer = csv.writer(hf)
                writer.writerow(("epoch", "train_loss", "val_uar", "val_accuracy", "val_macro_f1", "lr"))
                for epoch in range(1, epochs + 1):
                    model.train()
                    order = tr_t[torch.randperm(len(train_idx), generator=rng).to(device)]
                    total_loss = 0.0
                    for batch in batches(order, batch_size, training=True):
                        optimizer.zero_grad(set_to_none=True)
                        if mode == "wavlm6_only":
                            logits = model(tensors[3][batch])
                            loss = loss_fn(logits, y_t[batch])
                        else:
                            mx = int(tensors[1][batch].max())
                            logits, wav_logits, ac_logits, _ = model(
                                tensors[0][batch, :mx], tensors[1][batch],
                                tensors[2][batch], tensors[3][batch], mod_drop=0.20,
                            )
                            loss = (
                                loss_fn(logits, y_t[batch])
                                + 0.25 * loss_fn(wav_logits, y_t[batch])
                                + 0.35 * loss_fn(ac_logits, y_t[batch])
                            )
                        loss.backward()
                        optimizer.step()
                        total_loss += float(loss.detach().cpu()) * len(batch)
                    scheduler.step()

                    vp, _ = evaluate_indices(model, mode, tensors, va_t)
                    v_metrics = classification_metrics(y[val_idx], vp.argmax(axis=1))
                    tr_loss = total_loss / len(train_idx)
                    writer.writerow((epoch, tr_loss, v_metrics["uar"], v_metrics["accuracy"],
                                     v_metrics["macro_f1"], optimizer.param_groups[0]["lr"]))
                    if v_metrics["uar"] > best_val_uar:
                        best_val_uar = v_metrics["uar"]
                        best_epoch = epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            vp, _ = evaluate_indices(model, mode, tensors, va_t)
            tp_out, gate_out = evaluate_indices(model, mode, tensors, te_t)
            oof[test_idx] = tp_out
            val_probs[fold - 1, val_idx] = vp
            if gate_out is not None:
                oof_gates[test_idx] = gate_out
            fold_ids[test_idx] = fold

            layer_logits = (
                model.layer_logits if mode == "wavlm6_only" else model.wavlm.layer_logits
            ).detach().softmax(dim=0).cpu().tolist()
            layer_weights_by_fold.append(layer_logits)

            torch.save({
                "state_dict": best_state, "mode": mode, "width": width, "dropout": dropout,
                "seed": seed, "fold": fold, "epoch": best_epoch, "normalizer": normalizer,
                "ssl_mean": ssl_mean, "ssl_std": ssl_std, "layer_weights": layer_logits,
            }, seed_dir / f"fold_{fold}_checkpoint.pt")

            t_metrics = classification_metrics(y[test_idx], tp_out.argmax(axis=1))
            elapsed = perf_counter() - t0
            record = {
                "fold": fold, "training_clips": len(train_idx), "validation_clips": len(val_idx),
                "test_clips": len(test_idx), "validation_actors": VAL_ACTORS[fold - 1],
                "test_actors": TEST_ACTORS[fold - 1], "best_epoch": best_epoch,
                "parameters": n_params, "best_validation_uar": best_val_uar,
                "layer_weights": layer_logits, "training_seconds": elapsed, **t_metrics,
            }
            if gate_out is not None:
                record["mean_effective_gate"] = float(gate_out.mean())
            fold_records.append(record)
            save_json(seed_dir / "fold_results.json", fold_records)
            print(f"[{mode}] seed {seed} fold {fold} | val_uar={best_val_uar:.4f} "
                  f"test_uar={t_metrics['uar']:.4f} ep={best_epoch} ({elapsed:.1f}s)", flush=True)

        preds = oof.argmax(axis=1)
        np.savez_compressed(
            seed_dir / "predictions.npz", names=names, y=y, actor=actors, fold=fold_ids - 1,
            test_probabilities=oof, validation_probabilities=val_probs, pred=preds,
            effective_gate=oof_gates, layer_weights=np.asarray(layer_weights_by_fold, dtype=np.float32),
        )
        with (seed_dir / "oof.csv").open("w", encoding="utf-8", newline="") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(("name", "actor", "fold", "true_label", "predicted_label", *LABELS))
            for nm, ac, fd, yt, yp, sc in zip(names, actors, fold_ids, y, preds, oof):
                writer.writerow((nm, ac, fd, LABELS[yt], LABELS[yp], *sc.tolist()))

        pooled = classification_metrics(y, preds)
        seed_summary = {
            "seed": seed, "parameters": fold_records[0]["parameters"],
            "training_seconds": sum(r["training_seconds"] for r in fold_records),
            "layer_weights_mean": np.mean(layer_weights_by_fold, axis=0).tolist(),
            "folds": fold_records, **pooled,
        }
        save_json(seed_dir / "metrics.json", seed_summary)
        seed_results.append(seed_summary)
        print(f"[{mode}] seed {seed} POOLED UAR={pooled['uar']*100:.2f}% "
              f"Acc={pooled['accuracy']*100:.2f}% F1={pooled['macro_f1']*100:.2f}%", flush=True)

    summarize_runs(mode, seed_results, output_dir)
    return seed_results


def speaker_bootstrap(y, actors, preds_a_list, preds_b_list, draws: int = 10000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    actor_deltas = []
    for actor_id in range(1, 25):
        mask = actors == actor_id
        ya = y[mask]
        uars_a = [classification_metrics(ya, pa[mask])["uar"] for pa in preds_a_list]
        uars_b = [classification_metrics(ya, pb[mask])["uar"] for pb in preds_b_list]
        actor_deltas.append(float(np.mean(uars_b) - np.mean(uars_a)))
    arr = np.asarray(actor_deltas, dtype=np.float64)
    boot = arr[rng.integers(0, 24, size=(draws, 24))].mean(axis=1)
    lo, hi = np.quantile(boot, (0.025, 0.975))
    return {
        "draws": draws, "unit": "speaker", "delta": float(arr.mean()),
        "ci95": [float(lo), float(hi)],
        "actors_improved": int(np.sum(arr > 0)), "actors_total": 24,
        "by_seed": [
            float(classification_metrics(y, pb)["uar"] - classification_metrics(y, pa)["uar"])
            for pa, pb in zip(preds_a_list, preds_b_list)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic", type=Path, default=Path("features.npz"))
    parser.add_argument("--ssl", type=Path, default=Path("ssl_features.npz"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 142, 242])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.25)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for multi-seed gated fusion training")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    data = load_multilayer_data(args.acoustic, args.ssl)
    ctrl_dir = args.runs / "wavlm_6layer_control"
    dual_dir = args.runs / "gated_reslstm_wavlm"

    ctrl_runs = run_experiment("wavlm6_only", data, args.seeds, args.epochs,
                               args.batch_size, args.width, args.dropout, ctrl_dir, device)
    dual_runs = run_experiment("gated_dual", data, args.seeds, args.epochs,
                               args.batch_size, args.width, args.dropout, dual_dir, device)

    _, _, y, actors, names, _, _ = data
    ctrl_preds = [np.load(ctrl_dir / f"seed_{s}/predictions.npz")["pred"] for s in args.seeds]
    dual_preds = [np.load(dual_dir / f"seed_{s}/predictions.npz")["pred"] for s in args.seeds]
    old3_preds = [np.load(Path("runs/wavlm_only_control") / f"seed_{s}/predictions.npz")["pred"] for s in args.seeds]
    oldj_preds = [np.load(Path("runs/reslstm_wavlm_retrained") / f"seed_{s}/predictions.npz")["pred"] for s in args.seeds]

    # Also compute validation-selected late fusion with Frozen WavLM SVM
    svm_z = np.load("results/ssl/wavlm_svm_predictions.npz", allow_pickle=False)
    assert np.array_equal(svm_z["names"].astype(str), names)
    svm_test = svm_z["test_probabilities"]
    svm_val = svm_z["validation_probabilities"]

    ens_dir = Path("results/gated_svm_fusion")
    ens_dir.mkdir(parents=True, exist_ok=True)
    candidates = (0.0, 0.25, 0.50, 0.75, 1.0)
    ens_preds_list = []
    ens_records = {}
    ens_per_seed = []
    for s in args.seeds:
        dz = np.load(dual_dir / f"seed_{s}/predictions.npz", allow_pickle=False)
        d_test = dz["test_probabilities"]
        d_val = dz["validation_probabilities"]
        oof_ens = np.zeros_like(d_test)
        val_ens = np.full_like(d_val, np.nan)
        fold_sel = []
        for fold_idx in range(5):
            _, val_idx, test_idx = split_indices(actors, fold_idx)
            scores = []
            for w in candidates:
                vp = w * d_val[fold_idx, val_idx] + (1.0 - w) * svm_val[fold_idx, val_idx]
                scores.append((classification_metrics(y[val_idx], vp.argmax(axis=1))["uar"], -abs(w - 0.5), -w, w))
            best_v_uar = max(x[0] for x in scores)
            tied = sum(1 for x in scores if abs(x[0] - best_v_uar) < 1e-12)
            chosen_w = max(scores)[3]
            oof_ens[test_idx] = chosen_w * d_test[test_idx] + (1.0 - chosen_w) * svm_test[test_idx]
            val_ens[fold_idx, val_idx] = chosen_w * d_val[fold_idx, val_idx] + (1.0 - chosen_w) * svm_val[fold_idx, val_idx]
            fold_sel.append({"fold": fold_idx + 1, "dual_weight": chosen_w,
                             "validation_uar": best_v_uar, "tied_candidates": tied})
        ens_records[str(s)] = fold_sel
        ep = oof_ens.argmax(axis=1)
        ens_preds_list.append(ep)
        s_dir = ens_dir / f"seed_{s}"
        s_dir.mkdir(exist_ok=True)
        np.savez_compressed(s_dir / "predictions.npz", names=names, y=y, actor=actors,
                            fold=dz["fold"], test_probabilities=oof_ens,
                            validation_probabilities=val_ens, pred=ep)
        m = classification_metrics(y, ep)
        ens_per_seed.append({"seed": s, **m})

    audit_summary = {
        "seeds": args.seeds,
        "wavlm6_uar_mean": float(mean(r["uar"] for r in ctrl_runs)),
        "wavlm6_uar_std": float(pstdev(r["uar"] for r in ctrl_runs)),
        "gated_dual_uar_mean": float(mean(r["uar"] for r in dual_runs)),
        "gated_dual_uar_std": float(pstdev(r["uar"] for r in dual_runs)),
        "gated_svm_ens_uar_mean": float(mean(r["uar"] for r in ens_per_seed)),
        "gated_svm_ens_uar_std": float(pstdev(r["uar"] for r in ens_per_seed)),
        "gated_svm_ens_per_seed": ens_per_seed,
        "gated_svm_selection": ens_records,
        "contrasts": {
            "old3_to_wavlm6": speaker_bootstrap(y, actors, old3_preds, ctrl_preds),
            "old_joint_to_gated_dual": speaker_bootstrap(y, actors, oldj_preds, dual_preds),
            "old3_to_gated_dual": speaker_bootstrap(y, actors, old3_preds, dual_preds),
            "wavlm6_to_gated_dual": speaker_bootstrap(y, actors, ctrl_preds, dual_preds),
            "svm_to_gated_ens": speaker_bootstrap(y, actors, [svm_test.argmax(axis=1)] * 3, ens_preds_list),
            "gated_dual_to_gated_ens": speaker_bootstrap(y, actors, dual_preds, ens_preds_list),
        },
    }
    save_json(ens_dir / "audit.json", audit_summary)
    print("\n=== SUMMARY OF NEW GATED FUSION EXPERIMENTS ===", flush=True)
    print(json.dumps({k: v for k, v in audit_summary.items() if k != "gated_svm_selection"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

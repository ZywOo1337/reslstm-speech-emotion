"""Measure how the trained acoustic residual affects predictions on held-out actors."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from train import classification_metrics, save_json, split_indices
from train_gated_fusion import (
    GatedResLSTMWavLM, load_multilayer_data, normalize_fold_all, speaker_bootstrap,
)


SEEDS = (42, 142, 242)
ARCHIVE = Path("runs/gated_reslstm_wavlm")
VARIANTS = ("zero_residual", "constant_gate", "sample_gate")


@torch.inference_mode()
def interventions(model, tensors, training, testing):
    seq, length, prosody, ssl = tensors
    model.eval()

    def representations(ids):
        mx = int(length[ids].max())
        wav = model.wavlm.encode(ssl[ids])
        acoustic = model.encode_acoustic(seq[ids, :mx], length[ids], prosody[ids])
        gate = model.gate_net(torch.cat((wav, acoustic), dim=1))
        return wav, acoustic, gate

    train_gate = torch.cat([representations(ids)[2] for ids in np.array_split(training, 9)])
    wav, acoustic, gate = representations(testing)
    residual = torch.tanh(model.res_scale) * acoustic
    variants = (wav, wav + train_gate.mean(dim=0) * residual, wav + gate * residual)
    return [model.wavlm.head(variant).softmax(dim=1).numpy() for variant in variants]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/gate_inference_audit"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = load_multilayer_data(Path("features.npz"), Path("ssl_features.npz"))
    x, lengths, labels, actors, names, prosody, ssl = data
    args.output.mkdir(parents=True, exist_ok=False)
    predicted = {key: [] for key in VARIANTS}
    rows, replay = [], []
    for seed in SEEDS:
        archive = ARCHIVE / f"seed_{seed}"
        with np.load(archive / "predictions.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["names"], names)
            np.testing.assert_array_equal(stored["y"], labels)
            np.testing.assert_array_equal(stored["actor"], actors)
            reference = stored["test_probabilities"]
        oof = {key: np.full(reference.shape, np.nan, dtype=np.float32) for key in VARIANTS}
        for fold in range(5):
            train, _, test = split_indices(actors, fold)
            nx, npros, nssl, normalizer, _, _ = normalize_fold_all(x, lengths, prosody, ssl, train)
            tensors = tuple(map(torch.from_numpy, (nx, lengths, npros, nssl)))
            ckpt = torch.load(archive / f"fold_{fold + 1}_checkpoint.pt", map_location="cpu", weights_only=False)
            assert ckpt["normalizer"] == normalizer
            model = GatedResLSTMWavLM(pros_dim=npros.shape[1], width=ckpt["width"], dropout=ckpt["dropout"])
            model.load_state_dict(ckpt["state_dict"], strict=True)
            for key, scores in zip(VARIANTS, interventions(model, tensors, train, test)):
                oof[key][test] = scores
        replay_diff = float(np.max(np.abs(oof["sample_gate"] - reference)))
        assert replay_diff < 5e-3
        np.testing.assert_array_equal(oof["sample_gate"].argmax(axis=1), reference.argmax(axis=1))
        replay.append({"seed": seed, "max_probability_difference": replay_diff, "changed_test_classes": 0})
        row = {"seed": seed}
        for key, scores in oof.items():
            assert np.isfinite(scores).all()
            np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
            predictions = scores.argmax(axis=1)
            predicted[key].append(predictions)
            row[key] = classification_metrics(labels, predictions)
        rows.append(row)
        np.savez_compressed(args.output / f"seed_{seed}.npz", names=names, actors=actors, labels=labels, **oof)
    audit = {
        "checkpoints": len(SEEDS) * 5, "source": str(ARCHIVE),
        "device": "cpu", "torch": torch.__version__,
        "constant_gate": "Per-channel mean over training actors computed separately in each checkpoint",
        "by_seed": rows, "sample_gate_replay": replay,
        "means": {key: mean(row[key]["uar"] for row in rows) for key in VARIANTS},
        "paired_actor_bootstrap": {
            key: speaker_bootstrap(labels, actors, predicted[key], predicted["sample_gate"])
            for key in ("zero_residual", "constant_gate")
        },
    }
    save_json(args.output / "audit.json", audit)
    print(audit["means"], audit["paired_actor_bootstrap"], flush=True)


if __name__ == "__main__":
    main()

"""Train a speaker-robust ResLSTM-SA with acoustic and prosodic features only."""

import argparse
import csv
from pathlib import Path
import random
from statistics import mean, pstdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import (LABELS, TEST_ACTORS, VAL_ACTORS, batches, classification_metrics,
                   load_features, save_json, split_indices)


PRESETS = {
    "regularized": {"dropout": 0.35, "actor_reversal": 0.10, "noise": 0.05,
                    "weight_decay": 0.025, "prosody_width": 32},
    "no-adversary": {"dropout": 0.35, "actor_reversal": 0.0, "noise": 0.05,
                     "weight_decay": 0.025, "prosody_width": 32},
    "compact": {"dropout": 0.30, "actor_reversal": 0.05, "noise": 0.04,
                "weight_decay": 0.025, "prosody_width": 16},
}

# Derivatives of a quadratic least-squares fit on five adjacent frames.
VELOCITY = np.array([-2, -1, 0, 1, 2], dtype=np.float32) / 10
ACCELERATION = np.array([2, -1, -2, -1, 2], dtype=np.float32) / 7


def active_features(x, lengths, cepstral_center):
    """Trim boundary silence and append utterance-local cepstral dynamics."""
    sequences, masks = [], []
    for recording, length in zip(x, lengths):
        sequence = recording[:length].copy()
        energy = sequence[:, 0]
        low, high = np.percentile(energy, (10, 90))
        speech = energy >= low + 0.18 * (high - low)
        if speech.sum() < 5:
            speech[:] = True
        active = np.flatnonzero(speech)
        start, end = max(0, active[0] - 1), min(len(sequence), active[-1] + 2)
        # Preserve c0 and chroma. Subtract a fraction of the active MFCC mean
        # to weaken stationary vocal-tract and microphone differences.
        sequence[:, 1:34] -= cepstral_center * sequence[speech, 1:34].mean(axis=0)
        cepstra = np.pad(sequence[:, :14], ((2, 2), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(cepstra, 5, axis=0)
        velocity = windows @ VELOCITY
        acceleration = windows @ ACCELERATION
        sequences.append(np.concatenate((sequence, velocity, acceleration), axis=1)[start:end])
        masks.append(speech[start:end])

    new_lengths = np.asarray([len(sequence) for sequence in sequences])
    shape = (len(sequences), int(new_lengths.max()))
    frames = np.zeros((*shape, sequences[0].shape[1]), dtype=np.float32)
    active = np.zeros(shape, dtype=bool)
    for index, (sequence, mask) in enumerate(zip(sequences, masks)):
        frames[index, :len(sequence)] = sequence
        active[index, :len(mask)] = mask
    return frames, new_lengths, active


def fold_features(x, lengths, activity, prosody, training_indices, device):
    valid = np.arange(x.shape[1])[None, :] < lengths[:, None]
    training_frames = x[training_indices][activity[training_indices]].astype(np.float64)
    acoustic_center = training_frames.mean(axis=0)
    acoustic_scale = np.maximum(training_frames.std(axis=0), 1e-6)
    x = ((x - acoustic_center) / acoustic_scale).clip(-8, 8).astype(np.float32)
    x[~valid] = 0
    training_prosody = prosody[training_indices].astype(np.float64)
    prosody_center = training_prosody.mean(axis=0)
    prosody_scale = np.maximum(training_prosody.std(axis=0), 1e-6)
    prosody = ((prosody - prosody_center) / prosody_scale).clip(-8, 8).astype(np.float32)
    inputs = tuple(torch.as_tensor(value, device=device) for value in (x, lengths, activity, prosody))
    normalizer = {"x_mean": acoustic_center.tolist(), "x_std": acoustic_scale.tolist(),
                  "prosody_mean": prosody_center.tolist(), "prosody_std": prosody_scale.tolist()}
    return inputs, normalizer


class LocalResLSTM(nn.Module):
    def __init__(self, input_dim, prosody_dim, prosody_width, dropout, actor_reversal, noise):
        super().__init__()
        self.actor_reversal = actor_reversal
        self.noise = noise
        self.project = nn.Sequential(nn.Linear(input_dim, 46), nn.LayerNorm(46))
        self.lstm1 = nn.LSTM(46, 46, batch_first=True)
        self.lstm2 = nn.LSTM(46, 64, batch_first=True)
        self.residual_norm = nn.LayerNorm(46)
        self.attention = nn.Linear(64, 1, bias=False)
        self.context_norm = nn.LayerNorm(128)
        self.prosody = nn.Sequential(nn.Dropout(0.15), nn.Linear(prosody_dim, prosody_width),
                                     nn.LayerNorm(prosody_width), nn.SiLU())
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128 + prosody_width, len(LABELS))
        self.actor_classifier = nn.Linear(128 + prosody_width, 24) if actor_reversal else None
        for lstm in (self.lstm1, self.lstm2):
            nn.init.xavier_normal_(lstm.weight_ih_l0)
            nn.init.orthogonal_(lstm.weight_hh_l0)
            with torch.no_grad():
                for bias in (lstm.bias_ih_l0, lstm.bias_hh_l0):
                    bias.zero_()
                    bias[lstm.hidden_size:2 * lstm.hidden_size].fill_(1.0)

    def forward(self, x, activity, prosody, ramp=1.0):
        if self.training and self.noise:
            x = x + self.noise * torch.randn_like(x)
        initial = self.project(x)
        residual, _ = self.lstm1(initial)
        temporal, _ = self.lstm2(self.residual_norm(initial + residual))
        scores = self.attention(temporal).squeeze(-1).float().masked_fill(~activity, -torch.inf)
        weights = scores.softmax(dim=1).unsqueeze(-1)
        temporal = temporal.float()
        center = (weights * temporal).sum(dim=1)
        variance = (weights * (temporal - center[:, None, :]).square()).sum(dim=1)
        context = self.context_norm(torch.cat((center, (variance + 1e-5).sqrt()), dim=1))
        combined = torch.cat((context, self.prosody(prosody)), dim=1)
        logits = self.classifier(self.dropout(combined))
        if self.training and self.actor_classifier is not None:
            detached = combined.detach()
            reverse = detached + (detached - combined) * (self.actor_reversal * ramp)
            return logits, self.actor_classifier(reverse)
        return logits, None


def batch_inputs(inputs, indices):
    x, lengths, activity, prosody = inputs
    ending = int(lengths[indices].max())
    return x[indices, :ending], activity[indices, :ending], prosody[indices]


@torch.inference_mode()
def predict(model, inputs, indices, batch_size):
    model.eval()
    return torch.cat([model(*batch_inputs(inputs, batch))[0].softmax(dim=1).cpu()
                      for batch in batches(indices, batch_size, training=False)]).numpy()


def run_fold(args, data, indices, device, folder, seed, fold):
    x, lengths, activity, prosody, y, actors = data
    train_idx, val_idx, test_idx = indices
    fold_seed = seed + fold * 100
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    rng = torch.Generator().manual_seed(fold_seed)
    options = dict(PRESETS[args.preset])
    weight_decay = options.pop("weight_decay")
    model = LocalResLSTM(x.shape[2], prosody.shape[1], **options).to(device)
    n_parameters = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("actor_classifier."))
    inputs, normalizer = fold_features(x, lengths, activity, prosody, train_idx, device)
    train_ids, val_ids, test_ids, labels, speaker_labels = [
        torch.as_tensor(value, device=device) for value in (train_idx, val_idx, test_idx, y, actors - 1)
    ]
    counts = np.bincount(y[train_idx], minlength=len(LABELS))
    weights = torch.as_tensor((counts.mean() / counts) ** 0.75, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best = (-1.0, 0, None)
    start = perf_counter()
    with (folder / f"fold_{fold + 1}_history.csv").open("w", newline="", encoding="utf-8") as history:
        writer = csv.writer(history)
        writer.writerow(("epoch", "train_loss", "val_uar", "val_accuracy", "val_macro_f1", "lr"))
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = train_ids[torch.randperm(len(train_ids), generator=rng).to(device)]
            total_loss = torch.zeros((), device=device)
            ramp = min(1.0, (epoch - 1) / 12)
            for batch in batches(order, args.batch_size, training=True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=args.amp):
                    logits, speaker_logits = model(*batch_inputs(inputs, batch), ramp=ramp)
                    loss = F.cross_entropy(logits, labels[batch], weight=weights, label_smoothing=0.06)
                    speaker_loss = F.cross_entropy(speaker_logits, speaker_labels[batch]) if speaker_logits is not None else 0
                scaler.scale(loss + speaker_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss.add_(loss.detach() * len(batch))
            val_scores = predict(model, inputs, val_ids, args.batch_size)
            metrics = classification_metrics(y[val_idx], val_scores.argmax(axis=1))
            train_loss = float(total_loss.cpu()) / len(train_ids)
            writer.writerow((epoch, train_loss, metrics["uar"], metrics["accuracy"], metrics["macro_f1"],
                             optimizer.param_groups[0]["lr"]))
            history.flush()
            scheduler.step()
            if metrics["uar"] > best[0]:
                best = (metrics["uar"], epoch,
                        {key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
            if epoch == 1 or epoch % args.log_every == 0:
                print(f"seed {seed} fold {fold + 1} epoch {epoch:3}/{args.epochs} "
                      f"loss={train_loss:.4f} val UAR={metrics['uar']:.4f}", flush=True)
            if args.patience and epoch - best[1] >= args.patience:
                break

    best_uar, best_epoch, state = best
    model.load_state_dict(state)
    torch.save({"state_dict": state, "model": "local_reslstm", "labels": LABELS,
                "input_dim": x.shape[2], "prosody_dim": prosody.shape[1], "model_options": options,
                "normalizer": normalizer, "cepstral_center": args.cepstral_center, "seed": seed,
                "fold": fold + 1, "epoch": best_epoch}, folder / f"fold_{fold + 1}_checkpoint.pt")
    val_scores = predict(model, inputs, val_ids, args.batch_size)
    test_scores = predict(model, inputs, test_ids, args.batch_size)
    metrics = classification_metrics(y[test_idx], test_scores.argmax(axis=1))
    elapsed = perf_counter() - start
    result = {"fold": fold + 1, "training_clips": len(train_idx), "validation_clips": len(val_idx),
              "test_clips": len(test_idx), "validation_actors": VAL_ACTORS[fold], "test_actors": TEST_ACTORS[fold],
              "best_epoch": best_epoch, "parameters": n_parameters, "best_validation_uar": best_uar,
              "training_seconds": elapsed, **metrics}
    print(f"seed {seed} fold {fold + 1} done test UAR={metrics['uar']:.4f} "
          f"best_epoch={best_epoch} elapsed={elapsed:.1f}s", flush=True)
    return val_scores, test_scores, result


def run_seed(args, data, names, seed, output, device):
    *_, y, actors = data
    folder = output / f"seed_{seed}"
    folder.mkdir()
    prediction = np.zeros((len(y), len(LABELS)), dtype=np.float32)
    validation = np.full((len(TEST_ACTORS), len(y), len(LABELS)), np.nan, dtype=np.float32)
    fold_ids = np.empty(len(y), dtype=np.int64)
    folds = []
    for fold in range(len(TEST_ACTORS)):
        indices = split_indices(actors, fold)
        _, val_idx, test_idx = indices
        val_scores, test_scores, result = run_fold(args, data, indices, device, folder, seed, fold)
        validation[fold, val_idx] = val_scores
        prediction[test_idx] = test_scores
        fold_ids[test_idx] = fold
        folds.append(result)
        save_json(folder / "fold_results.json", folds)

    predicted = prediction.argmax(axis=1)
    np.savez_compressed(folder / "predictions.npz", names=names, y=y, actor=actors, fold=fold_ids,
                        test_probabilities=prediction, validation_probabilities=validation, pred=predicted)
    with (folder / "oof.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "actor", "fold", "true_label", "predicted_label", *LABELS))
        for name, actor, fold, label, pred, scores in zip(names, actors, fold_ids, y, predicted, prediction):
            writer.writerow((name, actor, fold + 1, LABELS[label], LABELS[pred], *scores.tolist()))
    result = {"seed": seed, "parameters": folds[0]["parameters"], "folds": folds,
              "training_seconds": sum(fold["training_seconds"] for fold in folds),
              **classification_metrics(y, predicted)}
    save_json(folder / "metrics.json", result)
    print(f"seed {seed} pooled test UAR={result['uar']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/local_reslstm"))
    parser.add_argument("--preset", choices=PRESETS, default="regularized")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0008)
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--cepstral-center", type=float, default=0.75)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.log_every) < 1 or args.patience < 0 or args.lr <= 0:
        parser.error("Invalid epoch, batch size, thread count, log frequency, patience, or learning rate")
    if not 0 <= args.cepstral_center <= 1:
        parser.error("--cepstral-center must be in [0, 1]")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 - 400 for seed in args.seeds):
        parser.error("Each seed must be distinct and between 0 and 2**32 - 401")
    choice = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available() or args.amp and choice != "cuda":
        parser.error("CUDA is required by the requested device or precision")

    device = torch.device(choice)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x, lengths, y, actors, names, prosody = load_features(args.features, use_prosody=True)
    x, lengths, activity = active_features(x, lengths, args.cepstral_center)
    data = (x, lengths, activity, prosody, y, actors)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(torch_version=torch.__version__, device=choice, model="local_reslstm", **PRESETS[args.preset])
    save_json(args.output / "config.json", config)
    results = [run_seed(args, data, names, seed, args.output, device) for seed in args.seeds]
    summary = {"model": "local_reslstm", "seeds": args.seeds, "parameters": results[0]["parameters"],
               "training_seconds": sum(result["training_seconds"] for result in results), "runs": results}
    for metric in ("uar", "accuracy", "macro_f1"):
        values = [result[metric] for result in results]
        summary.update({f"{metric}_mean": mean(values), f"{metric}_std": pstdev(values),
                        f"{metric}_max": max(values)})
    save_json(args.output / "summary.json", summary)
    print(f"Mean pooled test UAR={summary['uar_mean']:.4f} +- {summary['uar_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()

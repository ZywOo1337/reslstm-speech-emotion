"""Train and evaluate ResLSTM-SA on the DSPA 2026 RAVDESS speaker folds."""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# Mak-Sim/ResLSTM-SER, train.ipynb (MIT); DSPA 2026, 10.1109/DSPA69176.2026.11476771.
TEST_ACTORS = ((2, 5, 14, 15, 16), (3, 6, 7, 13, 18), (10, 11, 12, 19, 20),
               (8, 17, 21, 23, 24), (1, 4, 9, 22))
VAL_ACTORS = ((3, 6), (10, 11), (8, 17), (1, 14), (2, 5))
LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


def clip_projection(input_dim, width):
    return nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.SiLU())


class ResLSTM(nn.Module):
    def __init__(self, input_dim=46, hidden=64, dropout=0.2, masked=False, prosody_dim=0,
                 prosody_width=24, rnn_implementation="dense"):
        super().__init__()
        self.masked = masked
        self.rnn_implementation = rnn_implementation
        self.lstm1 = nn.LSTM(input_dim, input_dim, batch_first=True)
        self.lstm2 = nn.LSTM(input_dim, hidden, batch_first=True)
        self.residual_norm = nn.BatchNorm1d(input_dim)
        self.context_norm = nn.BatchNorm1d(hidden)
        self.attention = nn.Parameter(torch.empty(hidden, 1))
        self.prosody = None
        if prosody_dim:
            self.prosody = clip_projection(prosody_dim, prosody_width)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + (prosody_width if prosody_dim else 0), len(LABELS))
        self.initialize_weights()

    def initialize_weights(self):
        for layer in (self.lstm1, self.lstm2):
            nn.init.xavier_normal_(layer.weight_ih_l0)
            nn.init.orthogonal_(layer.weight_hh_l0)
            for bias in (layer.bias_ih_l0, layer.bias_hh_l0):
                nn.init.zeros_(bias)
                with torch.no_grad():
                    bias[layer.hidden_size:2 * layer.hidden_size].fill_(1.0)
        nn.init.xavier_normal_(self.attention)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def recurrent_output(self, layer, sequence, cpu_lengths):
        if cpu_lengths is None:
            return layer(sequence)[0]
        packed = pack_padded_sequence(sequence, cpu_lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = layer(packed)
        return pad_packed_sequence(packed_output, batch_first=True, total_length=sequence.shape[1])[0]

    def forward(self, sequence, lengths, prosody=None):
        valid = torch.arange(sequence.shape[1], device=sequence.device)[None, :] < lengths[:, None]
        packed_lengths = lengths.cpu() if self.rnn_implementation == "packed" else None
        first = self.recurrent_output(self.lstm1, sequence, packed_lengths)
        residual = (first + sequence).masked_fill(~valid[..., None], 0)
        residual = self.residual_norm(residual.transpose(1, 2)).transpose(1, 2)
        second = self.recurrent_output(self.lstm2, residual, packed_lengths)
        # Unidirectional LSTMs have the same valid outputs with dense execution as
        # with packing. Zeroing padded outputs restores the upstream attention input.
        second = second.masked_fill(~valid[..., None], 0)
        scores = (second @ self.attention).squeeze(-1)
        if self.masked:
            scores = scores.masked_fill(~valid, -torch.inf)
        context = self.context_norm((second * scores.softmax(dim=1)[..., None]).sum(dim=1))
        if self.prosody is not None:
            context = torch.cat((context, self.prosody(prosody)), dim=1)
        return self.classifier(self.dropout(context))


class WavLMOnly(nn.Module):
    """Ablate the recurrent branch while keeping the clip projection and classifier."""

    rnn_implementation = "none"

    def __init__(self, input_dim, width, dropout):
        super().__init__()
        self.prosody = clip_projection(input_dim, width)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width, len(LABELS))
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, sequence, lengths, clip_features):
        return self.classifier(self.dropout(self.prosody(clip_features)))


def split_indices(actors, fold):
    test = np.isin(actors, TEST_ACTORS[fold])
    validation = np.isin(actors, VAL_ACTORS[fold])
    return tuple(np.flatnonzero(mask) for mask in (~(test | validation), validation, test))


def classification_metrics(y, predictions):
    count = len(LABELS)
    cm = np.bincount(y * count + predictions, minlength=count * count).reshape(count, count)
    correct = np.diag(cm)
    recall = correct / np.maximum(cm.sum(axis=1), 1)
    precision = correct / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"uar": float(recall.mean()), "accuracy": float(correct.sum() / cm.sum()),
            "macro_f1": float(f1.mean()), "recall_by_class": dict(zip(LABELS, recall.tolist())),
            "confusion_matrix": cm.tolist()}


def load_features(path, use_prosody):
    with np.load(path, allow_pickle=False) as features:
        x = features["x"].astype(np.float32, copy=False)
        lengths = features["lengths"].astype(np.int64, copy=False)
        labels = features["y"].astype(np.int64, copy=False)
        actors = features["actor"].astype(np.int64, copy=False)
        names = features["names"].astype(str, copy=False)
        prosody = features["prosody"].astype(np.float32, copy=False) if use_prosody else None
    if x.ndim != 3 or x.shape[-1] != 46 or len(x) != 1440:
        raise ValueError("Expected 1,440 padded 46-dimensional RAVDESS feature sequences")
    if any(value.shape != (len(x),) for value in (lengths, labels, actors, names)):
        raise ValueError("Expected one length, label, actor ID, and filename per sample")
    if (set(actors.tolist()) != set(range(1, 25)) or len(set(names.tolist())) != len(x)
            or np.any((lengths < 1) | (lengths > x.shape[1])) or not np.isfinite(x).all()):
        raise ValueError("Invalid RAVDESS actor IDs, filenames, lengths, or feature values")
    expected_counts = np.array([4, 8, 8, 8, 8, 8, 8, 8])
    for actor in range(1, 25):
        if not np.array_equal(np.bincount(labels[actors == actor], minlength=8), expected_counts):
            raise ValueError(f"Unexpected emotion counts for actor {actor}")
    if prosody is not None and (prosody.ndim != 2 or len(prosody) != len(x)
                               or not np.isfinite(prosody).all()):
        raise ValueError("Expected one finite prosody vector per sample")
    return x, lengths, labels, actors, names, prosody


def normalize_features(x, lengths, prosody, training_indices, global_normalization):
    valid = np.arange(x.shape[1])[None, :] < lengths[:, None]
    statistic_rows = np.arange(len(x)) if global_normalization else training_indices
    frames = x[statistic_rows][valid[statistic_rows]].astype(np.float64)
    center, scale = frames.mean(axis=0), np.maximum(frames.std(axis=0), 1e-6)
    normalized_x = np.where(valid[..., None], (x - center) / scale, 0).astype(np.float32)
    normalizer = {"x_mean": center.tolist(), "x_std": scale.tolist()}
    normalized_prosody = None
    if prosody is not None:
        training_prosody = prosody[training_indices].astype(np.float64)
        center = training_prosody.mean(axis=0)
        scale = np.maximum(training_prosody.std(axis=0), 1e-6)
        normalized_prosody = ((prosody - center) / scale).clip(-8, 8).astype(np.float32)
        normalizer.update(prosody_mean=center.tolist(), prosody_std=scale.tolist())
    return normalized_x, normalized_prosody, normalizer


def batches(order, batch_size, training):
    chunks = list(order.split(batch_size))
    if training and len(chunks[-1]) == 1:
        chunks[-2:] = [torch.cat(chunks[-2:])]
    return chunks


def batch_inputs(inputs, indices):
    x, lengths, prosody = inputs
    max_length = int(lengths[indices].max())
    return x[indices, :max_length], lengths[indices], prosody[indices] if prosody is not None else None


@torch.inference_mode()
def predict(model, inputs, indices, batch_size):
    model.eval()
    return torch.cat([model(*batch_inputs(inputs, batch)).softmax(dim=1).cpu()
                      for batch in batches(indices, batch_size, training=False)]).numpy()


def run_fold(args, device, features, seed, fold, train_idx, val_idx, test_idx, folder, model_factory=None):
    x, lengths, y, _, _, prosody = features
    fold_seed = seed + (fold - 1) * 100
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    rng = torch.Generator().manual_seed(fold_seed)
    x, prosody, normalizer = normalize_features(x, lengths, prosody, train_idx,
                                                args.normalization == "global")
    make_tensor = lambda value: torch.as_tensor(value, device=device)
    inputs = (make_tensor(x), make_tensor(lengths), make_tensor(prosody) if prosody is not None else None)
    train_ids, val_ids = map(make_tensor, (train_idx, val_idx))
    test_ids = make_tensor(test_idx) if test_idx is not None else None
    labels = make_tensor(y)
    if model_factory is not None:
        model = model_factory(args)
    elif args.model == "wavlm_only":
        model = WavLMOnly(prosody.shape[1], args.prosody_width, args.dropout)
    else:
        model = ResLSTM(dropout=args.dropout, masked=args.model in ("masked", "improved"),
                        prosody_dim=0 if prosody is None else prosody.shape[1],
                        prosody_width=args.prosody_width,
                        rnn_implementation=getattr(args, "rnn_implementation", "dense"))
    model = model.to(device)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if args.model == "baseline" and count != 46_772:
        raise RuntimeError(f"Unexpected baseline parameter count {count}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.restart_period, T_mult=1, eta_min=args.lr * 0.01)
    class_weight = None
    if args.balance:
        classes = np.bincount(y[train_idx], minlength=len(LABELS))
        weights = (classes.mean() / classes) ** args.balance
        class_weight = make_tensor(weights.astype(np.float32))
    objective = nn.CrossEntropyLoss(weight=class_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best_uar, best_epoch, best_state = -1.0, 0, None
    start = perf_counter()
    history_path = folder / f"fold_{fold}_history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(("epoch", "train_loss", "val_uar", "val_accuracy", "val_macro_f1", "lr"))
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = train_ids[torch.randperm(len(train_idx), generator=rng).to(device)]
            total_loss = torch.zeros((), device=device)
            for batch in batches(order, args.batch_size, training=True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=args.amp):
                    prediction = model(*batch_inputs(inputs, batch))
                    loss = objective(prediction, labels[batch])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss.add_(loss.detach() * len(batch))
            validation_probabilities = predict(model, inputs, val_ids, args.batch_size)
            metrics = classification_metrics(y[val_idx], validation_probabilities.argmax(axis=1))
            train_loss = float(total_loss.cpu()) / len(train_idx)
            writer.writerow((epoch, train_loss, metrics["uar"], metrics["accuracy"],
                             metrics["macro_f1"], optimizer.param_groups[0]["lr"]))
            history.flush()
            scheduler.step()
            if metrics["uar"] > best_uar:
                best_uar, best_epoch = metrics["uar"], epoch
                best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            if epoch == 1 or epoch % args.log_every == 0:
                print(f"seed {seed} fold {fold} epoch {epoch:3}/{args.epochs}  "
                      f"loss={train_loss:.4f} val_uar={metrics['uar']:.4f}", flush=True)
            if args.patience and epoch - best_epoch >= args.patience:
                break

    model.load_state_dict(best_state)
    if not args.no_checkpoints:
        torch.save({"state_dict": best_state, "model": args.model, "labels": LABELS,
                    "dropout": args.dropout, "prosody_dim": model.prosody[0].in_features if model.prosody else 0,
                    "prosody_width": args.prosody_width, "normalizer": normalizer, "seed": seed, "fold": fold,
                    "rnn_implementation": model.rnn_implementation, "epoch": best_epoch},
                   folder / f"fold_{fold}_checkpoint.pt")
    validation_probabilities = predict(model, inputs, val_ids, args.batch_size)
    probabilities = predict(model, inputs, test_ids, args.batch_size) if test_ids is not None else None
    elapsed = perf_counter() - start
    result = {"fold": fold, "training_clips": len(train_idx), "validation_clips": len(val_idx),
              "validation_actors": VAL_ACTORS[fold - 1], "best_epoch": best_epoch, "parameters": count,
              "best_validation_uar": best_uar, "training_seconds": elapsed}
    evaluated_score = f"val_uar={best_uar:.4f}"
    if probabilities is not None:
        metrics = classification_metrics(y[test_idx], probabilities.argmax(axis=1))
        result.update(test_clips=len(test_idx), test_actors=TEST_ACTORS[fold - 1], **metrics)
        evaluated_score = f"test_uar={metrics['uar']:.4f}"
    print(f"seed {seed} fold {fold} done  {evaluated_score} "
          f"best_epoch={best_epoch} elapsed={elapsed:.1f}s", flush=True)
    return probabilities, validation_probabilities, result


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_seed(args, device, features, seed, output, fold_settings=None, model_factory=None):
    _, _, y, actors, names, _ = features
    folder = output / f"seed_{seed}"
    folder.mkdir(exist_ok=True)
    oof = np.zeros((len(y), len(LABELS)), dtype=np.float32)
    validation = np.full((5, len(y), len(LABELS)), np.nan, dtype=np.float32)
    fold_ids = np.zeros(len(y), dtype=np.int64)
    folds = []
    for fold in range(1, 6):
        train_idx, val_idx, test_idx = split_indices(actors, fold - 1)
        fold_args = args if fold_settings is None else argparse.Namespace(**(vars(args) | fold_settings[fold]))
        oof[test_idx], validation[fold - 1, val_idx], result = run_fold(
            fold_args, device, features, seed, fold, train_idx, val_idx, test_idx, folder, model_factory)
        if fold_settings is not None:
            result["optimizer_settings"] = fold_settings[fold]
        fold_ids[test_idx] = fold
        folds.append(result)
        save_json(folder / "fold_results.json", folds)

    predictions = oof.argmax(axis=1)
    np.savez_compressed(folder / "predictions.npz", names=names, y=y, actor=actors, fold=fold_ids - 1,
                        test_probabilities=oof, validation_probabilities=validation, pred=predictions)
    with (folder / "oof.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "actor", "fold", "true_label", "predicted_label", *LABELS))
        for name, actor, fold, label, predicted, scores in zip(names, actors, fold_ids, y, predictions, oof):
            writer.writerow((name, actor, fold, LABELS[label], LABELS[predicted], *scores.tolist()))
    result = {"seed": seed, "parameters": folds[0]["parameters"], "folds": folds,
              "training_seconds": sum(fold["training_seconds"] for fold in folds),
              **classification_metrics(y, predictions)}
    save_json(folder / "metrics.json", result)
    print(f"seed {seed} pooled test UAR={result['uar']:.4f} accuracy={result['accuracy']:.4f} "
          f"macro-F1={result['macro_f1']:.4f}", flush=True)
    return result


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    parser.add_argument("--model", choices=("baseline", "masked", "prosody", "improved", "wavlm_only"),
                        default="baseline")
    parser.add_argument("--name", help="Run folder name. Defaults to the model name.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--weight-decay", type=float, default=0.0016)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--restart-period", type=int, default=10)
    parser.add_argument("--patience", type=int, default=0, help="Optional validation-based early stopping.")
    parser.add_argument("--balance", type=float, default=0.0, help="Inverse class-frequency weighting exponent.")
    parser.add_argument("--prosody-width", type=int, default=24)
    parser.add_argument("--normalization", choices=("fold", "global"), default="fold",
                        help="Fit MFCC/chroma statistics on the training fold or mimic author notebook.")
    parser.add_argument("--rnn-implementation", choices=("dense", "packed"), default="dense",
                        help="Use the author's packed variable-length LSTM execution.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision.")
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed > 2**32 - 401 for seed in args.seeds):
        parser.error("seeds must be distinct integers from 0 through 2**32 - 401")
    if min(args.epochs, args.restart_period, args.prosody_width, args.threads, args.log_every) < 1:
        parser.error("epochs, restart period, prosody width, threads, and log frequency must be positive")
    if (args.batch_size < 2 or not 0 <= args.dropout < 1 or args.lr <= 0 or args.weight_decay < 0
            or args.patience < 0 or not 0 <= args.balance <= 1):
        parser.error("invalid batch size, dropout, learning rate, weight decay, patience, or class weighting")
    if args.name is not None and (Path(args.name).name != args.name or args.name in ("", ".", "..")):
        parser.error("name must be a single folder name")
    return args


def summarize_runs(model, results, output):
    summary = {"model": model, "seeds": [result["seed"] for result in results],
               "parameters": results[0]["parameters"],
               "training_seconds": sum(result["training_seconds"] for result in results), "runs": results}
    for metric in ("uar", "accuracy", "macro_f1"):
        values = [result[metric] for result in results]
        summary.update({f"{metric}_mean": mean(values), f"{metric}_std": pstdev(values),
                        f"{metric}_max": max(values)})
    save_json(output / "summary.json", summary)
    print(f"Mean pooled test UAR={summary['uar_mean']:.4f} +/- {summary['uar_std']:.4f}", flush=True)


def main():
    args = parse_arguments()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() returned false")
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    features = load_features(args.features, args.model in ("prosody", "improved", "wavlm_only"))
    if args.model == "wavlm_only" and features[-1].shape[1] != 1536:
        raise ValueError("wavlm_only requires the 1,536-dimensional features in joint_features.npz")
    output = args.runs / (args.name or args.model)
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(torch_version=torch.__version__, numpy_version=np.__version__, labels=LABELS,
                  actual_device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None)
    save_json(output / "config.json", config)
    print(f"Running {args.model} on {device}, results in {output}", flush=True)
    results = [run_seed(args, device, features, seed, output) for seed in args.seeds]
    summarize_runs(args.model, results, output)


if __name__ == "__main__":
    main()

"""Verify aligned out-of-fold predictions and generate the report figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


EMOTIONS = ["Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprise"]
TEST_ACTORS = [[2, 5, 14, 15, 16], [3, 6, 7, 13, 18], [10, 11, 12, 19, 20],
               [8, 17, 21, 23, 24], [1, 4, 9, 22]]
PAPER_MEAN = 0.6232
PAPER_BEST = 0.6517


def read_predictions(path, reference=None):
    with np.load(path, allow_pickle=False) as archive:
        rows = {key: archive[key] for key in ("names", "actor", "y", "fold", "test_probabilities")}
    order = np.argsort(rows["names"])
    rows = {key: values[order] for key, values in rows.items()}
    if len(order) != 1440 or len(set(rows["names"])) != 1440:
        raise ValueError(f"{path}: expected exactly 1,440 distinct files")
    for fold, actors in enumerate(TEST_ACTORS):
        if set(rows["actor"][rows["fold"] == fold]) != set(actors):
            raise ValueError(f"{path}: unexpected test speakers in fold {fold + 1}")
    codes = np.array([[int(part) for part in Path(name).stem.split("-")]
                      for name in rows["names"]])
    if not (np.all(codes[:, :2] == [3, 1]) and np.array_equal(codes[:, 2] - 1, rows["y"])
            and np.array_equal(codes[:, 6], rows["actor"])):
        raise ValueError(f"{path}: filenames disagree with labels or actor IDs")
    probabilities = rows.pop("test_probabilities")
    if (probabilities.shape != (1440, 8) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5)):
        raise ValueError(f"{path}: invalid probabilities")
    if reference is not None and any(not np.array_equal(reference[key], rows[key]) for key in rows):
        raise ValueError(f"{path}: sample IDs or ground truth disagree between methods")
    return rows, probabilities.argmax(1)


def compute_metrics(matrix):
    correct = np.diag(matrix)
    support = matrix.sum(axis=1)
    recall = correct / support
    f1 = 2 * correct / (support + matrix.sum(axis=0))
    return {"uar": float(recall.mean()), "accuracy": float(correct.sum() / support.sum()),
            "macro_f1": float(f1.mean()), "recall": recall.tolist()}


def method_predictions(label, paths, reference):
    candidates = []
    for path in paths:
        files = [path] if path.is_file() else sorted(path.glob("seed_*/predictions.npz"))
        if not files and (path / "predictions.npz").is_file():
            files = [path / "predictions.npz"]
        if not files:
            raise ValueError(f"{path}: OOF predictions were not found")
        candidates.extend(files)
    predictions = []
    for candidate in candidates:
        reference, predicted = read_predictions(candidate, reference)
        predictions.append(predicted)
    matrices = np.array([confusion_matrix(reference["y"], y_hat, labels=np.arange(8))
                         for y_hat in predictions])
    per_seed = [compute_metrics(matrix) for matrix in matrices]
    summary = {"label": label, "sources": [str(path) for path in paths],
               "prediction_files": [str(item) for item in candidates],
               "per_seed": per_seed, "confusion_mean": matrices.mean(0).tolist(),
               "fold_uar": []}
    for fold in range(5):
        mask = reference["fold"] == fold
        values = [compute_metrics(confusion_matrix(reference["y"][mask], p[mask], labels=np.arange(8)))["uar"]
                  for p in predictions]
        summary["fold_uar"].append(float(np.mean(values)))
    for key in ("uar", "accuracy", "macro_f1"):
        values = np.array([row[key] for row in per_seed])
        summary.update({f"{key}_mean": float(values.mean()), f"{key}_std": float(values.std()),
                        f"{key}_min": float(values.min()), f"{key}_max": float(values.max())})
    return reference, np.array(predictions), summary


def paired_interval(rows, baseline, improved, count=10000):
    """Bootstrap held-out speakers with the folds and fitted models treated as fixed."""
    rng = np.random.default_rng(2026)
    actor_differences = []
    for actor in range(1, 25):
        clips = rows["actor"] == actor
        y = rows["y"][clips]
        b = (baseline[:, clips] == y).mean(axis=0)
        a = (improved[:, clips] == y).mean(axis=0)
        actor_differences.append(np.mean([np.mean((a - b)[y == label]) for label in range(8)]))
    delta = np.asarray(actor_differences)
    resampled = delta[rng.integers(0, len(delta), (count, len(delta)))].mean(axis=1)
    return {"draws": count, "unit": "speaker", "delta": float(delta.mean()),
            "ci95": np.percentile(resampled, [2.5, 97.5]).tolist(),
            "actors_improved": int((delta > 1e-10).sum()), "actors_total": len(delta)}


def save_figures(out, methods):
    colors = ["#7c8796" if "baseline" in entry["label"].lower() or index == 0 else "#5c93a5"
              for index, entry in enumerate(methods)]
    colors[-1] = "#247e78"
    fig, ax = plt.subplots(figsize=(8.1, max(2.15, 0.49 * len(methods) + 0.8)))
    yy = np.arange(len(methods))
    uar = np.array([entry["uar_mean"] for entry in methods]) * 100
    spread = np.array([entry["uar_std"] for entry in methods]) * 100
    ax.barh(yy, uar, color=colors, height=0.5, xerr=spread, capsize=3,
            error_kw={"linewidth": 1, "ecolor": "#253341"})
    ax.axvline(PAPER_MEAN * 100, color="#718096", linestyle=":", label="Paper mean 62.32%")
    ax.axvline(PAPER_BEST * 100, color="#b24b33", linestyle="--", label="Paper maximum 65.17%")
    for index, value in enumerate(uar):
        ax.text(value + spread[index] + 0.8, index, f"{value:.2f}%", va="center", fontsize=9)
    ax.set(yticks=yy, yticklabels=[entry["label"] for entry in methods], xlim=(0, 100),
           xlabel="Pooled UAR (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False,
              fontsize=8, borderaxespad=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.savefig(out / "uar_comparison.png", dpi=210, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.35), layout="constrained")
    for ax, entry in zip(axes, (methods[0], methods[-1])):
        cm = np.array(entry["confusion_mean"])
        rates = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=100)
        ax.set(xticks=np.arange(8), yticks=np.arange(8), xticklabels=EMOTIONS,
               yticklabels=EMOTIONS, xlabel="Predicted", title=entry["label"])
        plt.setp(ax.get_xticklabels(), rotation=48, ha="right")
        for r, c in np.ndindex(rates.shape):
            ax.text(c, r, f"{rates[r, c]:.0f}", color="white" if rates[r, c] > 55 else "#222222",
                    va="center", ha="center", fontsize=7)
    axes[0].set_ylabel("True emotion")
    fig.savefig(out / "confusion.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="+", metavar="LABEL=PATH[,PATH]",
                        help="First method is the local baseline; last method is the principal improvement.")
    parser.add_argument("--out", default=Path("analysis"), type=Path)
    args = parser.parse_args()
    if len(args.method) < 2:
        parser.error("provide baseline and improvement predictions")
    reference = None
    methods, predictions = [], []
    for method in args.method:
        label, path_list = method.split("=", 1)
        reference, predicted, summary = method_predictions(label, list(map(Path, path_list.split(","))), reference)
        methods.append(summary)
        predictions.append(predicted)
    interval = paired_interval(reference, predictions[0], predictions[-1])
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"paper_mean_uar": PAPER_MEAN, "paper_max_uar": PAPER_BEST, "test_clips": 1440,
              "class_labels": EMOTIONS, "methods": methods, "paired_improvement": interval}
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        keys = ("label", "uar_mean", "uar_std", "uar_max", "accuracy_mean", "macro_f1_mean")
        writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(methods)
    save_figures(args.out, methods)
    for method in methods:
        print(f"{method['label']}: UAR {method['uar_mean']:.2%}, "
              f"accuracy {method['accuracy_mean']:.2%}, macro-F1 {method['macro_f1_mean']:.2%}")
    print(f"Paired change: {interval['delta']:.2%}; 95% speaker bootstrap interval {interval['ci95']}")


if __name__ == "__main__":
    main()

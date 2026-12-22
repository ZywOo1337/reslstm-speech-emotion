"""Execute the public Notebook's training cells with fixed, locally validated settings."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from train import classification_metrics, load_features, save_json, split_indices


SOURCE = Path("paper_source/ResLSTM-SER-main/train.ipynb")
CELLS = (2, 4, 6, 10, 14, 19, 23, 25, 27, 30)
SELECTION = Path("runs/baseline_notebook_lr/validation_selection.json")
MODULE = SOURCE.parent / "src/models/res_lstm.py"


def load_module_model():
    spec = importlib.util.spec_from_file_location("release_res_lstm", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ResLSTM_Multi_Att


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/author_notebook_replay"))
    parser.add_argument("--dependencies", type=Path, default=Path(".work/notebook_dependencies"))
    parser.add_argument("--attention-source", choices=("notebook", "module", "module-collapsed"), default="notebook")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires the Notebook's CUDA/AMP branch")
    torch.set_num_threads(4)
    if args.dependencies.is_dir():
        sys.path.insert(0, str(args.dependencies.resolve()))

    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    feature_settings = (34, 12, 4096, 2048)
    environment = {
        "__name__": "__author_notebook_replay__",
        "N_MFCC": feature_settings[0], "N_CHROMA": feature_settings[1],
        "N_FFT": feature_settings[2], "HOP_LENGTH": feature_settings[3],
    }
    cell_hashes = {}
    for idx in CELLS:
        code = "".join(notebook["cells"][idx]["source"])
        cell_hashes[str(idx)] = hashlib.sha256(code.encode()).hexdigest()
        exec(compile(code, f"{SOURCE} cell {idx}", "exec"), environment)
    if args.attention_source != "notebook":
        class ReleaseModel(load_module_model()):
            def forward(self, x, lengths):
                return super().forward(x, lengths)[0]

    features, lengths, labels, actors, names, _ = load_features(Path("features.npz"), False)
    paths = [f"Actor_{actor:02d}/{name}" for name, actor in zip(names, actors)]
    cached = {path: row[:length] for path, row, length in zip(paths, features, lengths)}
    data_dir = output / "normalized_cache"
    data_dir.mkdir()
    feature_template = str(data_dir / "X_{}_mfcc_{}_n_chroma_{}_nfft_{}_hop_size_{}.npy")
    y_template = str(data_dir / "Y_{}_{}_{}_{}.npy")
    ids_template = str(data_dir / "ids_{}_{}_{}.npy")
    environment.update({
        "glob": SimpleNamespace(glob=lambda pattern: paths),
        "extract_features": lambda file_path, **settings: cached[file_path],
        "EXTRACTED_DATA_DIR": str(data_dir),
    })
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    fold_settings = [row["selected_settings"] for row in selection]
    batch_sizes = {row["batch_size"] for row in fold_settings}
    assert len(batch_sizes) == 1
    save_json(output / "config.json", {
        "notebook": str(SOURCE), "notebook_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "cells_sha256": cell_hashes, "selection": str(SELECTION),
        "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
        "fold_settings": fold_settings, "epochs": environment["N_EPOCHS"],
        "device": str(environment["DEVICE"]), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "attention_source": args.attention_source,
        "module_sha256": hashlib.sha256(MODULE.read_bytes()).hexdigest() if args.attention_source != "notebook" else None,
        "input": "Audited raw frames in canonical filename order, exact Notebook global scaler and cached normalized tensors",
        "selection_note": "Never run the OOF-based Notebook Optuna cell. Use fold-local validation choices already archived.",
    })
    environment["process_dataset"]("cached", feature_template, y_template, ids_template, *feature_settings)

    AuthorDataset = environment["RavdessAudioDataset"]

    class CachedAuthorDataset(AuthorDataset):
        def __init__(self):
            super().__init__(feature_template, y_template.format(*feature_settings), ids_template.format(*feature_settings[:3]))
            self.items = [super(CachedAuthorDataset, self).__getitem__(i) for i in range(len(self))]

        def __getitem__(self, index):
            return self.items[index]

    dataset = CachedAuthorDataset()
    np.testing.assert_array_equal(dataset.y.numpy(), labels)
    np.testing.assert_array_equal(dataset.X_ids, actors)
    for fold in range(5):
        for exact, local in zip(dataset.get_kth_fold_inds(fold), split_indices(actors, fold)):
            np.testing.assert_array_equal(exact, local)

    current_fold = -1

    class FoldCheckpoint:
        def __init__(self, kind):
            self.kind = kind

        def __fspath__(self):
            return str(output / f"fold_{current_fold + 1}_{self.kind}.pt")

    device = environment["DEVICE"]

    def model_factory():
        nonlocal current_fold
        current_fold += 1
        kwargs = dict(input_size=46, hidden_size=64, num_layers=1, num_classes=8,
                      dropout_p=fold_settings[current_fold]["dropout"], device=str(device))
        if args.attention_source != "notebook":
            model = ReleaseModel(num_att=1, **kwargs).to(device)
            if args.attention_source == "module-collapsed":
                with torch.no_grad():
                    model.attention_vector.mul_(model.head_combine.weight.flatten())
                model.head_combine = torch.nn.Identity()
        else:
            model = environment["ResLSTM_SA"](**kwargs).to(device)
        assert sum(p.numel() for p in model.parameters()) == (46_773 if args.attention_source == "module" else 46_772)
        return model

    def optimizer_factory(model):
        settings = fold_settings[current_fold]
        return torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])

    def scheduler_factory(optimizer):
        settings = fold_settings[current_fold]
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=settings["restart_period"], T_mult=1, eta_min=settings["lr"] * 0.01,
        )

    start = perf_counter()
    probabilities, targets = environment["k_fold_cv"](
        dataset, model_factory, torch.nn.CrossEntropyLoss(), optimizer_factory,
        scheduler_factory, environment["N_EPOCHS"], 5, batch_sizes.pop(),
        FoldCheckpoint("initial"), FoldCheckpoint("best"),
    )
    oof = np.full((len(labels), 8), np.nan, dtype=np.float32)
    folds = []
    for fold, (pred, target) in enumerate(zip(probabilities, targets)):
        _, _, test = split_indices(actors, fold)
        np.testing.assert_array_equal(target.numpy(), labels[test])
        oof[test] = pred.numpy()
        folds.append({"fold": fold + 1, **classification_metrics(labels[test], pred.argmax(dim=1).numpy())})
    assert np.isfinite(oof).all()
    np.testing.assert_allclose(oof.sum(axis=1), 1, atol=1e-6)
    np.savez_compressed(output / "predictions.npz", names=names, labels=labels, actors=actors, oof=oof)
    results = {
        **classification_metrics(labels, oof.argmax(axis=1)),
        "folds": folds, "training_seconds": perf_counter() - start,
    }
    save_json(output / "metrics.json", results)
    print(f"Author Notebook cell replay UAR={results['uar']:.4%}, {results['training_seconds']:.1f} s")


if __name__ == "__main__":
    main()

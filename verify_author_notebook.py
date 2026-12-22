"""Independently replay the author's five saved model checkpoints on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from replay_author_notebook import MODULE, SOURCE, load_module_model
from train import load_features, save_json, split_indices
from train_gated_fusion import speaker_bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/author_notebook_replay"))
    parser.add_argument("--module-reference", type=Path, default=Path("runs/author_notebook_module"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    features, lengths, labels, actors, names, _ = load_features(Path("features.npz"), False)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == config["notebook_sha256"]
    code = "".join(json.loads(SOURCE.read_text(encoding="utf-8"))["cells"][19]["source"])
    assert hashlib.sha256(code.encode()).hexdigest() == config["cells_sha256"]["19"]
    namespace = dict(torch=torch, nn=nn, pack_padded_sequence=pack_padded_sequence,
                     pad_packed_sequence=pad_packed_sequence)
    exec(compile(code, f"{SOURCE} cell 19", "exec"), namespace)
    notebook_model = namespace["ResLSTM_SA"]
    kind = config.get("attention_source", "notebook")
    module_case = kind == "module"
    collapsed_case = kind == "module-collapsed"
    if module_case or collapsed_case:
        assert hashlib.sha256(MODULE.read_bytes()).hexdigest() == config["module_sha256"]
        module_model = load_module_model()
    scale_path = args.run / "normalized_cache"
    center = np.load(scale_path / "global_mean.npy")
    scale = np.load(scale_path / "global_std.npy")
    frames = torch.from_numpy(((features - center) / scale).astype(np.float32))
    valid = torch.arange(features.shape[1])[None, :] < torch.from_numpy(lengths)[:, None]
    frames.masked_fill_(~valid[..., None], 0)
    with np.load(args.run / "predictions.npz", allow_pickle=False) as data:
        for observed, expected in ((data["names"], names), (data["labels"], labels), (data["actors"], actors)):
            np.testing.assert_array_equal(observed, expected)
        expected_prob = data["oof"]
    assert abs(balanced_accuracy_score(labels, expected_prob.argmax(axis=1)) - metrics["uar"]) < 1e-12
    replay = np.full_like(expected_prob, np.nan)
    collapsed_max = 0.0
    for fold, settings in enumerate(config["fold_settings"]):
        _, _, test = split_indices(actors, fold)
        kwargs = dict(input_size=46, hidden_size=64, num_layers=1, num_classes=8,
                      dropout_p=settings["dropout"], device="cpu")
        state = torch.load(args.run / f"fold_{fold + 1}_best.pt", map_location="cpu", weights_only=True)
        model = module_model(num_att=1, **kwargs) if module_case or collapsed_case else notebook_model(**kwargs)
        if collapsed_case:
            model.head_combine = nn.Identity()
            src = args.module_reference / f"fold_{fold + 1}_initial.pt"
            ref = torch.load(src, map_location="cpu", weights_only=True)
            trial = torch.load(args.run / f"fold_{fold + 1}_initial.pt", map_location="cpu", weights_only=True)
            ref["attention_vector"] = ref["attention_vector"] * ref.pop("head_combine.weight").flatten()
            assert ref.keys() == trial.keys()
            for key, value in ref.items():
                torch.testing.assert_close(value, trial[key], rtol=0, atol=0)
        model.load_state_dict(state, strict=True)
        if module_case:
            collapsed = notebook_model(**kwargs)
            scale = state.pop("head_combine.weight")
            state["attention_vector"] = state["attention_vector"] @ scale.T
            collapsed.load_state_dict(state, strict=True)
            collapsed.eval()
        model.eval()
        with torch.inference_mode():
            for ids in torch.as_tensor(test).split(settings["batch_size"]):
                lens = torch.from_numpy(lengths[ids])
                inputs = frames[ids, :int(lens.max())]
                logits = model(inputs, lens)
                if module_case or collapsed_case:
                    logits = logits[0]
                if module_case:
                    difference = torch.max(torch.abs(collapsed(inputs, lens) - logits)).item()
                    collapsed_max = max(collapsed_max, difference)
                replay[ids] = logits.softmax(dim=1).numpy()
    np.testing.assert_allclose(replay.sum(axis=1), 1, atol=1e-6)
    maximum = float(np.max(np.abs(replay - expected_prob)))
    assert maximum < 5e-3
    with np.load("runs/baseline_notebook_lr/seed_42/predictions.npz", allow_pickle=False) as dense:
        np.testing.assert_array_equal(dense["names"], names)
        contrast = speaker_bootstrap(labels, actors, [dense["pred"]], [expected_prob.argmax(axis=1)])
    audit = {
        "device": "cpu", "checkpoints": 5, "test_rows": len(replay),
        "test_uar": float(balanced_accuracy_score(labels, replay.argmax(axis=1))),
        "max_absolute_probability_error": maximum,
        "changed_class_count": int(np.count_nonzero(replay.argmax(axis=1) != expected_prob.argmax(axis=1))),
        "native_minus_dense_seed_42": contrast,
    }
    if module_case:
        with np.load("runs/author_notebook_replay/predictions.npz", allow_pickle=False) as base:
            np.testing.assert_array_equal(base["names"], names)
            audit["module_minus_notebook"] = speaker_bootstrap(
                labels, actors, [base["oof"].argmax(axis=1)], [expected_prob.argmax(axis=1)])
        audit["collapsed_projection_max_abs_logit_error"] = collapsed_max
        assert collapsed_max < 1e-4
    if collapsed_case:
        with np.load(args.module_reference / "predictions.npz", allow_pickle=False) as full:
            np.testing.assert_array_equal(full["names"], names)
            audit["module_minus_collapsed"] = speaker_bootstrap(
                labels, actors, [expected_prob.argmax(axis=1)], [full["oof"].argmax(axis=1)])
        with np.load("runs/author_notebook_replay/predictions.npz", allow_pickle=False) as base:
            np.testing.assert_array_equal(base["names"], names)
            audit["collapsed_minus_notebook"] = speaker_bootstrap(
                labels, actors, [base["oof"].argmax(axis=1)], [expected_prob.argmax(axis=1)])
        audit["initial_weights_match_after_collapsing"] = True
    save_json(args.run / "cpu_replay.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

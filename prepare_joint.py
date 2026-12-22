"""Join aligned, frozen WavLM clip embeddings with the ResLSTM input cache."""

import argparse
from pathlib import Path

import numpy as np


LAYERS = ("layer_06", "layer_08", "layer_10")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic", type=Path, default=Path("features.npz"))
    parser.add_argument("--wavlm", type=Path, default=Path("ssl_features.npz"))
    parser.add_argument("--output", type=Path, default=Path("joint_features.npz"))
    args = parser.parse_args()
    with np.load(args.acoustic, allow_pickle=False) as archive:
        features = {key: archive[key] for key in ("x", "lengths", "y", "actor", "names")}
    with np.load(args.wavlm, allow_pickle=False) as archive:
        sample_ids = archive["names"]
        if not np.array_equal(sample_ids, features["names"]):
            raise ValueError("Acoustic and WavLM caches must have identical ordered WAV names")
        layers = [archive[key] for key in LAYERS]
    if any(layer.shape != (len(sample_ids), 1536) or not np.isfinite(layer).all() for layer in layers):
        raise ValueError("Expected 1,536 finite WavLM statistics per clip and layer")
    # train.py projects this utterance-level branch next to the acoustic context.
    features["prosody"] = np.mean(layers, axis=0, dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp.npz")
    np.savez_compressed(temporary, **features)
    temporary.replace(args.output)
    print(f"Saved {args.output}: {features['prosody'].shape[1]} WavLM features per recording")


if __name__ == "__main__":
    main()

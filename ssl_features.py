"""Cache frozen WavLM Base+ representations from the RAVDESS speech WAV archive."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import warnings
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
import torchaudio


RAVDESS_RATE = 48000
MODEL_RATE = 16000
LAYERS = (2, 4, 6, 8, 10, 12)


def make_model():
    bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
    # Use the official architecture without letting get_model make a download.
    return torchaudio.models.wavlm_model(**bundle._params)


def read_waveform(archive, member):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Chunk \\(non-data\\) not understood.*", category=wavfile.WavFileWarning)
        rate, samples = wavfile.read(BytesIO(archive.read(member)))
    if rate != RAVDESS_RATE or samples.ndim not in (1, 2) or samples.dtype != np.int16 or not len(samples):
        raise ValueError(f"Expected nonempty 16-bit PCM at 48 kHz in {member.filename}.")
    # Base+ expects full-scale floating point PCM and no utterance standardization.
    normalized = samples.astype(np.float32) / np.float32(32768)
    if normalized.ndim == 2:
        normalized = normalized.mean(axis=1)
    return resample_poly(normalized, MODEL_RATE, RAVDESS_RATE)


@torch.inference_mode()
def pool_batch(model, waveforms, device):
    # TorchAudio's WavLM attention does not accept the encoder's padding mask.
    # Equal-length inputs also avoid changing the front-end group normalization.
    batch = torch.from_numpy(np.stack(waveforms)).to(device)
    hidden, _ = model.extract_features(batch, num_layers=max(LAYERS))
    states = torch.stack([hidden[layer - 1] for layer in LAYERS]).float()
    std, mean = torch.std_mean(states, dim=2, correction=0)
    pooled = torch.cat((mean, std), dim=-1)
    return pooled.cpu().numpy(), states.size(2)


def extract(archive_path, reference_path, weights_path, output, batch_size, device, limit):
    with np.load(reference_path, allow_pickle=False) as reference:
        names = reference["names"]
    if names.ndim != 1 or not len(names) or len(set(names.tolist())) != len(names):
        raise ValueError("Expected a one-dimensional array of unique WAV names in the reference features.")
    if limit:
        names = names[:limit]

    model = make_model()
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    model.eval().requires_grad_(False).to(device)
    encoder_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"WavLM Base+ on {device}. Extracting {len(names)} clips with batch size {batch_size}.", flush=True)

    frame_lengths = np.empty(len(names), dtype=np.int64)
    with ZipFile(archive_path) as archive:
        members = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename).name
            if name in members and name.lower().endswith(".wav"):
                raise ValueError(f"Duplicate WAV name in archive: {name}")
            members[name] = member
        missing = [name for name in names if name not in members]
        if missing:
            raise ValueError(f"Reference names absent from the WAV archive: {missing[:5]}")
        # Neighboring file sizes make equal-duration batches more likely.
        order = sorted(range(len(names)), key=lambda index: members[names[index]].file_size)
        batch_results = None
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            by_length = defaultdict(list)
            for index in indices:
                waveform = read_waveform(archive, members[names[index]])
                by_length[waveform.size].append((index, waveform))
            for group in by_length.values():
                group_indices, waveforms = zip(*group)
                pooled, frames = pool_batch(model, waveforms, device)
                if batch_results is None:
                    batch_results = np.empty((len(LAYERS), len(names), pooled.shape[-1]), dtype=np.float32)
                batch_results[:, group_indices, :] = pooled
                frame_lengths[list(group_indices)] = frames
            if start % (20 * batch_size) == 0 or start + len(indices) == len(order):
                print(f"Extracted {start + len(indices)}/{len(names)}", flush=True)

    if batch_results is None or not np.isfinite(batch_results).all():
        raise ValueError("Expected finite representation vectors for every clip.")
    groups = {f"layer_{layer:02d}": vectors for layer, vectors in zip(LAYERS, batch_results)}
    with weights_path.open("rb") as checkpoint_file:
        sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(
        temporary, names=names, frame_lengths=frame_lengths, encoder_params=encoder_params,
        checkpoint_sha256=sha256, layer_numbers=LAYERS, **groups,
    )
    temporary.replace(output)
    print(f"Saved {output.resolve()} with {len(LAYERS)} groups of {batch_results.shape[-1]} features.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", default=Path("features.npz"), type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="Local TorchAudio wavlm_base_plus.pth file.")
    parser.add_argument("--output", default=Path("ssl_features.npz"), type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Only process the first N names for a smoke test.")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Thread count, batch size, and optional clip limit must be positive.")
    if not args.weights.is_file():
        parser.error(f"Local WavLM weights do not exist at {args.weights}")
    torch.set_num_threads(args.threads)
    choice = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    extract(args.archive, args.reference, args.weights, args.output, args.batch_size, torch.device(choice), args.limit)


if __name__ == "__main__":
    main()

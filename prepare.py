"""Extract the published ResLSTM-SER inputs and additional prosody from RAVDESS."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import librosa
import numpy as np
from scipy import fft, signal
from threadpoolctl import threadpool_limits


SAMPLE_RATE = 48000
N_FFT = 4096
HOP_LENGTH = 2048
N_MFCC = 34
N_CHROMA = 12
PITCH_RATE = 8000
PITCH_FRAME = 360
PITCH_HOP = 80
WAV_PATTERN = re.compile(r"03-01-0([1-8])-0([12])-0([12])-0([12])-(\d{2})\.wav", re.I)
EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprised")


def get_baseline_features(audio, sample_rate):
    # Both functions use the same centered periodic-Hann power spectrum.
    spectrum = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    mel = librosa.feature.melspectrogram(S=spectrum, sr=sample_rate, n_fft=N_FFT)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(
        S=spectrum, sr=sample_rate, n_fft=N_FFT, n_chroma=N_CHROMA
    )
    return np.concatenate((mfcc.T, chroma.T), axis=1), spectrum.T


def pitch_track(audio):
    downsampled = signal.resample_poly(audio, PITCH_RATE, SAMPLE_RATE)
    padded = np.pad(downsampled, PITCH_FRAME // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, PITCH_FRAME)[::PITCH_HOP]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frames = frames - frames.mean(axis=1, keepdims=True)

    lag_min = int(PITCH_RATE / 500)
    lag_max = int(PITCH_RATE / 67)
    lags = np.arange(lag_max + 2)
    fft_size = fft.next_fast_len(2 * PITCH_FRAME - 1)
    spectrum = fft.rfft(frames, n=fft_size, axis=1)
    correlation = fft.irfft(np.abs(spectrum) ** 2, n=fft_size, axis=1)[:, lags]
    energy = np.pad(np.cumsum(frames ** 2, axis=1), ((0, 0), (1, 0)))
    overlap_left = energy[:, PITCH_FRAME - lags]
    overlap_right = energy[:, -1:] - energy[:, lags]
    correlation /= np.sqrt(np.maximum(overlap_left * overlap_right, 1e-20))
    np.clip(correlation, -1, 1, out=correlation)

    candidates = correlation[:, lag_min:lag_max + 1]
    is_peak = (candidates > correlation[:, lag_min - 1:lag_max]) & (
        candidates >= correlation[:, lag_min + 1:lag_max + 2]
    )
    peak_values = np.where(is_peak, candidates, -1)
    acceptable = is_peak & (candidates >= np.maximum(0.50, 0.91 * peak_values.max(axis=1, keepdims=True)))
    peak = acceptable.argmax(axis=1) + lag_min
    rows = np.arange(len(peak))
    left = correlation[rows, peak - 1]
    center = correlation[rows, peak]
    right = correlation[rows, peak + 1]
    offset = 0.5 * (right - left) / np.maximum(2 * center - left - right, 1e-7)
    f0 = PITCH_RATE / (peak + np.clip(offset, -0.5, 0.5))

    # Relative energy removes leading and trailing silence without normalizing loudness.
    active = rms >= max(1e-5, 0.035 * float(np.quantile(rms, 0.95)))
    if not active.any():
        active[np.argmax(rms)] = True
    voiced = active & acceptable.any(axis=1)
    log_rms = 20 * np.log10(np.maximum(rms, 1e-7))
    return f0, center, log_rms, active, voiced


def waveform_statistics(audio, baseline, spectrum, sample_rate):
    pitch, periodicity, level, active, voiced = pitch_track(audio)
    names = []
    values = []

    def emit(name, value):
        names.append(name)
        values.append(value)

    def summarize(name, data):
        q10, q25, q50, q75, q90 = np.percentile(data, (10, 25, 50, 75, 90)) if data.size else np.zeros(5)
        emit(name + "_mean", data.mean() if data.size else 0)
        emit(name + "_std", data.std() if data.size else 0)
        emit(name + "_p10", q10)
        emit(name + "_median", q50)
        emit(name + "_p90", q90)
        emit(name + "_iqr", q75 - q25)

    active_frames = np.flatnonzero(active)
    voiced_frames = np.flatnonzero(voiced)
    emit("pitch_voiced_fraction", voiced.sum() / active.sum())
    emit("pitch_voiced_segments_per_sec", (1 + np.count_nonzero(np.diff(voiced_frames) > 1)) / (len(audio) / sample_rate) if voiced_frames.size else 0)
    semitones = 12 * np.log2(pitch / 100)
    summarize("pitch_f0_semitones", semitones[voiced])
    summarize("pitch_periodicity", periodicity[voiced])
    pitch_pairs = voiced[1:] & voiced[:-1]
    pitch_moves = np.abs(np.diff(semitones)[pitch_pairs])
    summarize("pitch_movement", pitch_moves)
    periods = 1 / pitch
    jitter = np.abs(np.diff(periods))[pitch_pairs] / ((periods[1:] + periods[:-1])[pitch_pairs] / 2)
    emit("pitch_jitter", np.median(jitter) if jitter.size else 0)
    if voiced_frames.size >= 2:
        times = voiced_frames / (PITCH_RATE / PITCH_HOP)
        pitch_slope = np.polyfit(times, semitones[voiced], 1)[0]
    else:
        pitch_slope = 0
    emit("pitch_slope_semitones_per_sec", pitch_slope)

    emit("energy_active_duration_sec", len(active_frames) * PITCH_HOP / PITCH_RATE)
    emit("energy_span_sec", (active_frames[-1] - active_frames[0] + 1) * PITCH_HOP / PITCH_RATE)
    emit("energy_active_fraction", active.mean())
    emit("energy_peak_db", level.max())
    summarize("energy_active_db", level[active])
    summarize("energy_voiced_db", level[voiced])
    summarize("energy_movement_db", np.abs(np.diff(level)[active[1:] & active[:-1]]))
    for index, band in enumerate(np.array_split(active_frames, 3)):
        emit(f"energy_segment_{index + 1}_median_db", np.median(level[band]) if len(band) else 0)

    frame_energy = spectrum.sum(axis=1)
    spectral_active = frame_energy >= max(1e-12, float(frame_energy.max()) * 1e-3)
    if not spectral_active.any():
        spectral_active[np.argmax(frame_energy)] = True
    active_spectrum = spectrum[spectral_active]
    normalized = active_spectrum / np.maximum(active_spectrum.sum(axis=1, keepdims=True), 1e-12)
    frequencies = fft.rfftfreq(N_FFT, 1 / sample_rate)
    centroid = normalized @ frequencies
    summarize("spectral_centroid_hz", centroid)
    bandwidth = np.sqrt(np.sum(normalized * (frequencies[None, :] - centroid[:, None]) ** 2, axis=1))
    summarize("spectral_bandwidth_hz", bandwidth)
    for low, high in ((0, 400), (400, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 24001)):
        band_power = normalized[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
        summarize(f"spectral_band_{low}_{high}_db", 10 * np.log10(np.maximum(band_power, 1e-10)))

    active_mfcc = baseline[spectral_active, :20]
    cepstral_delta = np.diff(baseline[:, :20], axis=0)[spectral_active[1:] & spectral_active[:-1]]
    for index, coefficients in enumerate(active_mfcc.T):
        summarize(f"cepstral_mfcc_{index:02d}", coefficients)
        delta = cepstral_delta[:, index]
        emit(f"cepstral_mfcc_{index:02d}_delta_abs_mean", np.abs(delta).mean() if delta.size else 0)

    return np.asarray(values, dtype=np.float32), names


def read_source(stack, source):
    if source.is_dir():
        entries = [(path.name, path) for path in source.rglob("*.wav")]

        def load(path):
            return librosa.load(path, sr=None)
    else:
        archive = stack.enter_context(ZipFile(source))
        entries = [(PurePosixPath(member).name, member) for member in archive.namelist()]

        def load(member):
            return librosa.load(BytesIO(archive.read(member)), sr=None)

    records = []
    for name, location in entries:
        match = WAV_PATTERN.fullmatch(name)
        if match is None:
            continue
        emotion, intensity, statement, repetition, actor = map(int, match.groups())
        if 1 <= actor <= 24:
            records.append((actor, name, emotion - 1, intensity, statement, repetition, location))
    records.sort(key=lambda record: record[:2])
    return records, load


def prepare(source, output, workers, limit):
    cache = output.resolve().parent / ".work" / "numba_cache"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache))
    # Use one BLAS thread inside each worker to avoid nested worker pools.
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1, user_api="blas"))
        records, load = read_source(stack, source)
        if len({record[1] for record in records}) != len(records):
            raise ValueError("Duplicate speech recordings found in the dataset source.")
        actor_counts = np.bincount([record[0] for record in records], minlength=25)
        if len(records) != 1440 or not np.all(actor_counts[1:] == 60):
            raise ValueError(f"Expected 60 speech recordings for each of 24 actors. Found {len(records)} recordings.")
        if limit is not None:
            records = records[:limit]

        def extract(record):
            audio, sample_rate = load(record[-1])
            if sample_rate != SAMPLE_RATE or not len(audio) or not np.isfinite(audio).all():
                raise ValueError(f"Expected valid 48 kHz audio in {record[1]}, got {sample_rate} Hz.")
            baseline, spectrum = get_baseline_features(audio, sample_rate)
            prosody, names = waveform_statistics(audio, baseline, spectrum, sample_rate)
            return baseline, prosody, names

        print(f"Extracting {len(records)} recordings with {workers} worker(s), librosa {librosa.__version__}.", flush=True)
        # Initialize librosa's lazy routines before launching workers.
        features = [extract(records[0])]
        if workers == 1:
            remaining = map(extract, records[1:])
        else:
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            remaining = executor.map(extract, records[1:])
        for done, feature in enumerate(remaining, start=2):
            features.append(feature)
            if done % 120 == 0 or done == len(records):
                print(f"Extracted {done}/{len(records)}", flush=True)

    sequences, descriptors, names = zip(*features)
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int64)
    x = np.zeros((len(records), int(lengths.max()), N_MFCC + N_CHROMA), dtype=np.float32)
    total = np.zeros(N_MFCC + N_CHROMA, dtype=np.float64)
    squared_total = np.zeros_like(total)
    for index, sequence in enumerate(sequences):
        x[index, :lengths[index]] = sequence
        total += sequence.sum(axis=0)
        squared_total += (sequence ** 2).sum(axis=0)
    global_mean = total / lengths.sum()
    global_std = np.sqrt(np.maximum(squared_total / lengths.sum() - global_mean ** 2, 1e-8))
    prosody = np.stack(descriptors)
    if not (np.isfinite(x).all() and np.isfinite(prosody).all()):
        raise ValueError("Non-finite values in the extracted features.")

    actor, filenames, emotion, intensity, statement, repetition, _ = zip(*records)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(
        temporary, x=x, lengths=lengths, y=np.asarray(emotion), actor=np.asarray(actor),
        names=np.asarray(filenames), emotions=np.asarray(EMOTIONS), prosody=prosody,
        prosody_names=np.asarray(names[0]), global_mean=global_mean, global_std=global_std,
        intensity=np.asarray(intensity), statement=np.asarray(statement), repetition=np.asarray(repetition),
    )
    temporary.replace(output)
    print(f"Saved {output.resolve()} | sequences {x.shape} | prosody {prosody.shape}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official speech ZIP or extracted actor directory.")
    parser.add_argument("--output", default=Path("features.npz"), type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Only extract the first N clips for a smoke test.")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive.")
    prepare(args.source, args.output, args.workers, args.limit)


if __name__ == "__main__":
    main()

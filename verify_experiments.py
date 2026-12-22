"""Audit the direct ResLSTM–WavLM experiment and replay its checkpoints on CPU."""

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import platform
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from train import ResLSTM


ROOT = Path(__file__).resolve().parent
RUNS = ('runs/reslstm_wavlm', 'runs/reslstm_wavlm_confirmed')
NOTEBOOK = 'paper_source/ResLSTM-SER-main/train.ipynb'
AUDIO = 'Audio_Speech_Actors_01-24.zip'
AUDIO_MD5 = 'bc696df654c87fed845eb13823edef8a'
WEIGHTS = 'wavlm_base_plus.pth'
SSL_CACHE = 'ssl_features.npz'
ACOUSTIC_CACHE = 'features.npz'
JOINT_CACHE = 'joint_features.npz'
JOIN_LAYERS = (6, 8, 10)
EXPECTED_SEEDS = (42, 142, 242)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def fingerprint(relative, files):
    path = ROOT / relative
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    files[str(relative).replace('\\', '/')] = {'bytes': path.stat().st_size, 'sha256': digest}
    return digest


def original_splits():
    notebook = read_json(NOTEBOOK)
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if 'def get_kth_fold_inds' not in source or 'folds_val =' not in source:
            continue
        method = next(node for node in ast.walk(ast.parse(source))
                      if isinstance(node, ast.FunctionDef) and node.name == 'get_kth_fold_inds')
        names = {'folds', 'folds_val'}
        assigns = {node.targets[0].id: ast.literal_eval(node.value) for node in method.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in names}
        return assigns['folds'], assigns['folds_val']
    raise ValueError('The upstream notebook lacks speaker split definitions.')


def check_caches(files):
    keys = ('x', 'lengths', 'y', 'actor', 'names')
    with np.load(ROOT / JOINT_CACHE, allow_pickle=False) as archive:
        x, lengths, y, actor, names, wavlm = [archive[k] for k in (*keys, 'prosody')]
    with np.load(ROOT / ACOUSTIC_CACHE, allow_pickle=False) as archive:
        for key, value in zip(keys, (x, lengths, y, actor, names), strict=True):
            require(np.array_equal(value, archive[key]), f'Joint {key} differs from the acoustic cache.')
    require(x.ndim == 3 and x.shape[0] == 1440 and x.shape[-1] == 46
            and np.isfinite(x).all() and np.all((lengths > 0) & (lengths <= x.shape[1])),
            'Invalid acoustic feature shape, frame count, or values.')
    require(len(set(names)) == len(names) == 1440, 'Expected 1,440 unique clip names.')
    codes = np.array([[int(field) for field in PurePosixPath(name).stem.split('-')] for name in names])
    require(np.all(codes[:, :2] == [3, 1]) and np.array_equal(codes[:, 2] - 1, y)
            and np.array_equal(codes[:, 6], actor), 'Cache labels or actors disagree with the WAV names.')
    require(np.array_equal(np.unique(actor), np.arange(1, 25)), 'Expected actors 1–24.')
    for speaker in range(1, 25):
        require(np.array_equal(np.bincount(y[actor == speaker], minlength=8), [4, 8, 8, 8, 8, 8, 8, 8]),
                f'Unexpected class distribution for actor {speaker}.')
    with (ROOT / AUDIO).open('rb') as source:
        audio_md5 = hashlib.file_digest(source, 'md5').hexdigest()
    require(audio_md5 == AUDIO_MD5, 'RAVDESS archive does not have the published Zenodo checksum.')
    files[AUDIO]['published_md5'] = audio_md5
    with ZipFile(ROOT / AUDIO) as archive:
        source_names = [PurePosixPath(member.filename).name for member in archive.infolist()
                        if member.filename.lower().endswith('.wav')]
        require(len(source_names) == 1440 and set(source_names) == set(names), 'WAV archive disagrees with the cache.')

    weight_hash = fingerprint(WEIGHTS, files)
    with np.load(ROOT / SSL_CACHE, allow_pickle=False) as archive:
        encoder_params = int(archive['encoder_params'])
        require(np.array_equal(archive['names'], names), 'Frozen cache clip IDs do not align with joint features.')
        require(str(archive['checkpoint_sha256']) == weight_hash, 'WavLM checkpoint SHA differs from the cached SHA.')
        layers = [archive[f'layer_{number:02d}'] for number in JOIN_LAYERS]
        require(wavlm.shape == (1440, 1536) and np.isfinite(wavlm).all()
                and np.array_equal(wavlm, np.mean(layers, axis=0, dtype=np.float32)),
                'Joint WavLM branch differs from the independent per-clip layer mean.')
    return (x, lengths, y, actor, names, wavlm), encoder_params


def metrics(y, pred):
    counts = np.bincount(y * 8 + pred, minlength=64).reshape(8, 8)
    correct = counts.diagonal()
    support = counts.sum(axis=1)
    return {'uar': float(np.mean(correct / support)), 'accuracy': float(correct.sum() / counts.sum()),
            'macro_f1': float(np.mean(2 * correct / (support + counts.sum(axis=0)))),
            'confusion_matrix': counts.tolist()}


def require_normalizer(stats, x, lengths, wavlm, train_idx, label):
    valid = np.arange(x.shape[1])[None, :] < lengths[train_idx, None]
    frames = x[train_idx][valid].astype(np.float64)
    embeddings = wavlm[train_idx].astype(np.float64)
    expected = {'x_mean': frames.mean(0), 'x_std': np.maximum(frames.std(0), 1e-6),
                'prosody_mean': embeddings.mean(0), 'prosody_std': np.maximum(embeddings.std(0), 1e-6)}
    for key, value in expected.items():
        np.testing.assert_allclose(stats[key], value, atol=1e-12, rtol=1e-12, err_msg=f'{label} {key}')


def normalized_rows(x, lengths, wavlm, rows, stats):
    selected = x[rows]
    selected_lengths = lengths[rows]
    valid = np.arange(selected.shape[1])[None, :] < selected_lengths[:, None]
    sequence = np.where(valid[..., None], (selected - stats['x_mean']) / stats['x_std'], 0).astype(np.float32)
    embedding = ((wavlm[rows] - stats['prosody_mean']) / stats['prosody_std']).clip(-8, 8).astype(np.float32)
    return tuple(torch.as_tensor(value) for value in (sequence, selected_lengths, embedding))


@torch.inference_mode()
def replay(model, data, batch_size):
    sequence, lengths, embedding = data
    probabilities = []
    for start in range(0, len(lengths), batch_size):
        rows = slice(start, start + batch_size)
        size = int(lengths[rows].max())
        probabilities.append(model(sequence[rows, :size], lengths[rows], embedding[rows]).softmax(1).numpy())
    return np.concatenate(probabilities)


def compare_scores(actual, stored, names, tolerance, label):
    require(actual.shape == stored.shape and np.isfinite(stored).all()
            and np.allclose(stored.sum(axis=1), 1, atol=1e-6) and np.all(stored >= 0),
            f'{label} invalid prediction arrays.')
    errors = np.max(np.abs(actual - stored), axis=1)
    max_error = float(errors.max())
    diff = actual.argmax(axis=1) != stored.argmax(axis=1)
    two = np.sort(stored[diff], axis=1)[:, -2:]
    require(max_error <= tolerance and np.all(two[:, 1] - two[:, 0] <= 2 * errors[diff] + 1e-7),
            f'{label} has replay differences beyond cross-device tolerance.')
    changes = [
        {'clip': str(names[row]), 'stored_class_id': int(stored[row].argmax()),
         'cpu_class_id': int(actual[row].argmax()), 'stored_top_two_margin': float(margin),
         'max_score_error': float(errors[row])}
        for row, margin in zip(np.flatnonzero(diff), two[:, 1] - two[:, 0], strict=True)
    ]
    return {'n': len(actual), 'changed_argmax': len(changes), 'max_score_error': max_error,
            'near_tie_cases': changes}


def check_fold(directory, index, seed, config, record, data, predictions, test_speakers, val_speakers, files, tolerance):
    x, lengths, y, actors, names, wavlm = data
    stored_test, stored_validation, fold_id = predictions
    label = f'seed {seed}, fold {index + 1}'
    test = np.isin(actors, test_speakers)
    val = np.isin(actors, val_speakers)
    train_idx, val_idx, test_idx = map(np.flatnonzero, (~(test | val), val, test))
    require(not np.any(test & val) and np.array_equal(test, fold_id == index)
            and np.isnan(stored_validation[index, ~val]).all(), f'{label} has split overlap or misaligned predictions.')
    require(record['test_actors'] == test_speakers and record['validation_actors'] == val_speakers
            and record['training_clips'] == len(train_idx) and record['validation_clips'] == len(val_idx)
            and record['test_clips'] == len(test_idx), f'{label} has inconsistent speaker/count metadata.')

    history_path = directory / f'fold_{index + 1}_history.csv'
    with (ROOT / history_path).open(newline='', encoding='utf-8') as source:
        history = list(csv.DictReader(source))
    best = max(history, key=lambda row: float(row['val_uar']))
    require([int(row['epoch']) for row in history] == list(range(1, config['epochs'] + 1)),
            f'{label} does not have a complete epoch log.')
    require(int(best['epoch']) == record['best_epoch'] and np.isclose(float(best['val_uar']), record['best_validation_uar']),
            f'{label} checkpoint epoch does not match the first validation UAR maximum.')
    measured_val = metrics(y[val], stored_validation[index, val].argmax(axis=1))['uar']
    measured_test = metrics(y[test], stored_test[test].argmax(axis=1))
    require(np.isclose(measured_val, record['best_validation_uar'], atol=1e-12, rtol=1e-12)
            and measured_test['confusion_matrix'] == record['confusion_matrix'], f'{label} metric/label mismatch.')
    require(np.isfinite(record['training_seconds']) and record['training_seconds'] > 0, f'{label} invalid timing.')

    checkpoint = directory / f'fold_{index + 1}_checkpoint.pt'
    fingerprint(history_path, files)
    fingerprint(checkpoint, files)
    state = torch.load(ROOT / checkpoint, map_location='cpu', weights_only=True)
    require(state['seed'] == seed and state['fold'] == index + 1 and state['epoch'] == record['best_epoch']
            and state['model'] == 'improved' and state['prosody_dim'] == 1536
            and state['prosody_width'] == config['prosody_width'] == 48
            and state['dropout'] == config['dropout'], f'{label} checkpoint metadata mismatch.')
    stats = state['normalizer']
    require_normalizer(stats, x, lengths, wavlm, train_idx, label)
    model = ResLSTM(dropout=state['dropout'], masked=True, prosody_dim=1536, prosody_width=48).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(trainable == record['parameters'] == 121_028 and model.classifier.in_features == 112,
            f'{label} checkpoint architecture/parameters mismatch.')

    val_input = normalized_rows(x, lengths, wavlm, val_idx, stats)
    test_input = normalized_rows(x, lengths, wavlm, test_idx, stats)
    test_replay = replay(model, test_input, config['batch_size'])
    val_replay = replay(model, val_input, config['batch_size'])
    replay_test = compare_scores(test_replay, stored_test[test], names[test], tolerance, label + ' test')
    replay_validation = compare_scores(val_replay, stored_validation[index, val], names[val], tolerance,
                                       label + ' validation')
    with torch.inference_mode():
        sequence, frames, embedding = (value[:16] for value in test_input)
        logits = model(sequence, frames, embedding)
        no_acoustic = model(torch.zeros_like(sequence), frames, embedding)
        no_ssl = model(sequence, frames, torch.zeros_like(embedding))
        branch_changes = {'acoustic': float((logits - no_acoustic).abs().max()),
                          'wavlm': float((logits - no_ssl).abs().max())}
        require(min(branch_changes.values()) > 1e-4, f'{label} an input branch has no measurable effect.')
    return {'fold': index + 1, 'train_speakers': sorted(set(actors[train_idx].tolist())),
            'validation_speakers': val_speakers, 'test_speakers': test_speakers,
            'train_n': len(train_idx), 'validation_n': len(val_idx), 'test_n': len(test_idx),
            'epochs_logged': len(history), 'best_epoch': state['epoch'], 'training_seconds': record['training_seconds'],
            'test_metrics': measured_test, 'replay_test': replay_test, 'replay_validation': replay_validation,
            'branch_max_logit_change_when_zeroed': branch_changes}, test_replay.argmax(axis=1)


def check_run(run_name, data, splits, files, tolerance):
    folder = Path(run_name)
    cfg_path, sum_path = folder / 'config.json', folder / 'summary.json'
    config, summary = read_json(cfg_path), read_json(sum_path)
    fingerprint(cfg_path, files)
    fingerprint(sum_path, files)
    require(config['features'] == JOINT_CACHE and config['normalization'] == 'fold' and config['model'] == 'improved'
            and config['actual_device'] == 'cuda' and config['gpu'] == 'NVIDIA GeForce RTX 4060 Laptop GPU'
            and config['amp'] and config['epochs'] == 45 and config['patience'] == 0,
            f'{run_name} run configuration differs from the expected direct CUDA experiment.')
    y, actors, names = data[2:5]
    results = []
    for seed in config['seeds']:
        directory = folder / f'seed_{seed}'
        prediction_path, results_path = directory / 'predictions.npz', directory / 'metrics.json'
        fingerprint(prediction_path, files)
        fingerprint(results_path, files)
        reported = read_json(results_path)
        require(reported['seed'] == seed, f'{directory} seed metadata mismatch.')
        with np.load(ROOT / prediction_path, allow_pickle=False) as archive:
            for key, value in zip(('y', 'actor', 'names'), (y, actors, names), strict=True):
                require(np.array_equal(archive[key], value), f'{directory} prediction {key} is out of alignment.')
            test, validation, fold_id, predicted = [archive[key] for key in
                                                     ('test_probabilities', 'validation_probabilities', 'fold', 'pred')]
        require(test.shape == (1440, 8) and validation.shape == (5, 1440, 8)
                and np.array_equal(np.unique(fold_id), np.arange(5))
                and np.array_equal(test.argmax(axis=1), predicted), f'{directory} unexpected prediction arrays.')
        folds, replayed = [], np.full(len(y), -1, dtype=int)
        for index, (test_speakers, val_speakers) in enumerate(zip(*splits, strict=True)):
            checked, cpu_predictions = check_fold(directory, index, seed, config, reported['folds'][index], data,
                                                   (test, validation, fold_id), test_speakers, val_speakers, files, tolerance)
            folds.append(checked)
            replayed[fold_id == index] = cpu_predictions
            print(f"seed {seed} fold {index + 1} tested {checked['test_n']} | "
                  f"matched labels {checked['test_n'] - checked['replay_test']['changed_argmax']} | "
                  f"max score difference {checked['replay_test']['max_score_error']:.2e}", flush=True)
        actual, replayed_metrics = metrics(y, predicted), metrics(y, replayed)
        require(actual['confusion_matrix'] == reported['confusion_matrix'] and all(
            np.isclose(reported[key], actual[key], atol=1e-12, rtol=1e-12) for key in ('uar', 'accuracy', 'macro_f1')),
            f'{directory} pooled metric recomputation failed.')
        seconds = sum(value['training_seconds'] for value in folds)
        require(np.isclose(seconds, reported['training_seconds'], atol=1e-9, rtol=0), f'{directory} timing mismatch.')
        results.append({'seed': seed, 'folder': str(directory).replace('\\', '/'), 'folds': folds,
                        'saved_scores_recomputed': actual, 'cpu_replay_metrics': replayed_metrics,
                        'training_seconds': seconds, 'recorded_device': config['actual_device'],
                        'recorded_gpu': config['gpu'], 'recorded_torch_version': config['torch_version'],
                        'recorded_amp': config['amp']})
    require(summary['seeds'] == config['seeds'] and np.isclose(summary['training_seconds'], sum(
        result['training_seconds'] for result in results), atol=1e-9, rtol=0), f'{folder} run summary timing/seed mismatch.')
    for key in ('uar', 'accuracy', 'macro_f1'):
        values = [result['saved_scores_recomputed'][key] for result in results]
        for stat, expected in (('mean', np.mean(values)), ('std', np.std(values)), ('max', np.max(values))):
            require(np.isclose(summary[f'{key}_{stat}'], expected, atol=1e-12, rtol=1e-12),
                    f'{folder} {key} {stat} mismatch.')
    return results


def check_waveform_samples(samples, names):
    if not samples:
        return []
    from ssl_features import LAYERS, make_model, pool_batch, read_waveform

    clips = np.linspace(0, len(names) - 1, samples, dtype=int)
    model = make_model().eval().requires_grad_(False)
    state = torch.load(ROOT / WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state
    checked = []
    with ZipFile(ROOT / AUDIO) as source, np.load(ROOT / SSL_CACHE, allow_pickle=False) as cache:
        members = {PurePosixPath(entry.filename).name: entry for entry in source.infolist()}
        cached_rows = [cache[f'layer_{layer:02d}'][clips] for layer in LAYERS]
        for index, row in enumerate(clips):
            name = names[row]
            wave = read_waveform(source, members[name])
            ssl, frames = pool_batch(model, [wave], torch.device('cpu'))
            expected = np.stack([values[index] for values in cached_rows])
            error = float(np.abs(ssl[:, 0] - expected).max())
            require(frames == cache['frame_lengths'][row] and error < 0.005,
                    f'WavLM waveform replay failed for {name}, max feature error {error}.')
            checked.append({'name': name, 'n_encoder_frames': frames, 'max_feature_error': error})
            print(f'waveform {name} reproduced | max feature difference {error:.2e}', flush=True)
    return checked


def current_environment(threads):
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    return {'platform': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'scipy': version('scipy'), 'torchaudio': version('torchaudio'),
            'cuda_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'replay_device': 'cpu', 'cpu_threads': threads, 'current_nvidia_smi': gpu}


def check_retrained(folder, originals, files):
    """Compare new CUDA training output to the three original prediction sets."""
    repeat_config = read_json(folder / 'config.json')
    require(repeat_config['seeds'] == list(EXPECTED_SEEDS), 'CUDA retraining seed list differs.')
    require(repeat_config['actual_device'] == 'cuda', 'Retraining was not recorded as CUDA.')
    fingerprint(folder / 'config.json', files)
    records = []
    for old in originals:
        source = Path(old['folder'])
        repeat = folder / f"seed_{old['seed']}"
        source_config = read_json(source.parent / 'config.json')
        keys = ('features', 'model', 'epochs', 'batch_size', 'lr', 'weight_decay', 'dropout',
                'restart_period', 'patience', 'balance', 'prosody_width', 'normalization',
                'actual_device', 'amp', 'gpu', 'torch_version')
        require(all(repeat_config.get(key) == source_config.get(key) for key in keys),
                f'{repeat} differs from the original training configuration.')
        fingerprint(repeat / 'predictions.npz', files)
        fingerprint(repeat / 'metrics.json', files)
        result = read_json(repeat / 'metrics.json')
        for fold in range(1, 6):
            checkpoint_file = f'fold_{fold}_checkpoint.pt'
            history_file = f'fold_{fold}_history.csv'
            fingerprint(repeat / checkpoint_file, files)
            fingerprint(repeat / history_file, files)
            earlier = torch.load(ROOT / source / checkpoint_file, map_location='cpu', weights_only=True)
            later = torch.load(ROOT / repeat / checkpoint_file, map_location='cpu', weights_only=True)
            first_weights, second_weights = earlier['state_dict'], later['state_dict']
            require(first_weights.keys() == second_weights.keys() and all(
                torch.equal(value, second_weights[key]) for key, value in first_weights.items()),
                f'{repeat} fold {fold} contains different model tensors.')
            require((ROOT / source / history_file).read_bytes() == (ROOT / repeat / history_file).read_bytes(),
                    f'{repeat} fold {fold} contains a different epoch history.')
        with np.load(ROOT / source / 'predictions.npz', allow_pickle=False) as first, np.load(
                ROOT / repeat / 'predictions.npz', allow_pickle=False) as second:
            for key in ('names', 'actor', 'y', 'fold'):
                require(np.array_equal(first[key], second[key]), f'{repeat} has different {key}.')
            before, after = first['test_probabilities'], second['test_probabilities']
            old_val, new_val = first['validation_probabilities'], second['validation_probabilities']
            require(np.array_equal(np.isnan(old_val), np.isnan(new_val)),
                    f'{repeat} has different validation rows.')
            max_test_error = float(np.abs(before - after).max())
            max_val_error = float(np.nanmax(np.abs(old_val - new_val)))
            changed_labels = int(np.count_nonzero(before.argmax(1) != after.argmax(1)))
            recomputed = metrics(second['y'], after.argmax(1))
            require(np.isclose(result['uar'], recomputed['uar'], atol=1e-12, rtol=0),
                    f'{repeat} UAR does not match its predictions.')
            require(max_test_error < 0.001 and max_val_error < 0.001,
                    f'{repeat} differences exceed the comparison tolerance.')
        records.append({'seed': old['seed'], 'test_prediction_count': len(before),
                        'identical_checkpoint_state_dicts': 5, 'identical_epoch_histories': 5,
                        'changed_test_labels': changed_labels, 'test_max_error': max_test_error,
                        'validation_max_error': max_val_error, 'uar': recomputed['uar'],
                        'training_seconds': result['training_seconds']})
        print(f"CUDA retrain seed {old['seed']} | matches {len(before) - changed_labels}/{len(before)} "
              f"| max score difference {max_test_error:.2e}", flush=True)
    return records


def check_recomputed_wavlm(path, files):
    """Verify all cached feature arrays against a second raw-audio pass."""
    fingerprint(path, files)
    with np.load(ROOT / SSL_CACHE, allow_pickle=False) as old, np.load(ROOT / path, allow_pickle=False) as new:
        for key in ('names', 'frame_lengths', 'layer_numbers', 'encoder_params', 'checkpoint_sha256'):
            require(np.array_equal(old[key], new[key]), f'WavLM re-extraction changed {key}.')
        errors = {}
        for layer in old['layer_numbers']:
            key = f'layer_{layer:02d}'
            require(old[key].shape == new[key].shape, f'WavLM re-extraction changed {key} shape.')
            maximum_error = float(np.abs(old[key] - new[key]).max())
            require(maximum_error < 0.005, f'WavLM re-extraction differs on {key}: {maximum_error}.')
            errors[key] = maximum_error
        count = len(old['names'])
    print(f'WavLM full raw-audio pass | {count} recordings | max feature difference {max(errors.values()):.2e}',
          flush=True)
    return {'recording_count': count, 'maximum_absolute_error_by_layer': errors}


def history_peak(path, epochs):
    with (ROOT / path).open(newline='', encoding='utf-8') as source:
        log = list(csv.DictReader(source))
    require([int(row['epoch']) for row in log] == list(range(1, epochs + 1)),
            f'{path} has an incomplete epoch history.')
    best = max(log, key=lambda row: float(row['val_uar']))
    return int(best['epoch']), float(best['val_uar'])


def check_baseline_reproduction(folders, data, splits, files):
    """Recompute the validation-only choices and held-out metrics for the h64 reruns."""
    x, lengths, y, actors, names, _ = data
    selector = folders[0]
    options = read_json(selector / 'config.json')
    selections = read_json(selector / 'validation_selection.json')
    fingerprint('reproduce_baseline.py', files)
    require([record['fold'] for record in selections] == list(range(1, 6)),
            'Expected five validation selection records.')
    for index, record in enumerate(selections):
        fold = index + 1
        val_speakers = splits[1][index]
        require(record['selection_metric'] == 'validation_uar', f'Fold {fold} used the wrong tuning metric.')
        require([trial['preset'] for trial in record['trials']] == options['presets'],
                f'Fold {fold} used unexpected candidates.')
        for trial in record['trials']:
            history = selector / 'screen' / f'fold_{fold}' / trial['preset'] / f'fold_{fold}_history.csv'
            fingerprint(history, files)
            epoch, score = history_peak(history, options['screen_epochs'])
            require(trial['validation_actors'] == val_speakers and 'test_clips' not in trial
                    and 'uar' not in trial and epoch == trial['best_epoch']
                    and score == trial['best_validation_uar'], f'Fold {fold}: inconsistent trial {trial["preset"]}.')
        winner = max(record['trials'], key=lambda trial: trial['best_validation_uar'])
        require(record['selected'] == winner['preset'] and record['selected_settings'] == winner['settings'],
                f'Fold {fold} selected settings disagree with validation scores.')

    final_runs = []
    for folder in folders:
        cfg_path, selection_path = folder / 'config.json', folder / 'validation_selection.json'
        cfg = read_json(cfg_path)
        require(cfg['model'] == 'baseline' and cfg['normalization'] == 'fold'
                and cfg['features'] == ACOUSTIC_CACHE and cfg['actual_device'] == 'cuda'
                and read_json(selection_path) == selections, f'{folder} differs from the locked selection.')
        fingerprint(cfg_path, files)
        fingerprint(selection_path, files)
        for seed in cfg['seeds']:
            run = folder / f'seed_{seed}'
            records = read_json(run / 'fold_results.json')
            fingerprint(run / 'predictions.npz', files)
            with np.load(ROOT / run / 'predictions.npz', allow_pickle=False) as bundle:
                require(all(np.array_equal(bundle[key], values)
                            for key, values in (('names', names), ('y', y), ('actor', actors))),
                        f'{run} has inconsistent test IDs or labels.')
                probabilities = bundle['test_probabilities']
                require(probabilities.shape == (1440, 8) and np.isfinite(probabilities).all(),
                        f'{run} has invalid test predictions.')
                for index, record in enumerate(records):
                    fold = index + 1
                    test, val = (np.isin(actors, group[index]) for group in splits)
                    require(np.array_equal(test, bundle['fold'] == index)
                            and not np.any(test & val) and np.isnan(bundle['validation_probabilities'][index, ~val]).all()
                            and record['optimizer_settings'] == selections[index]['selected_settings'],
                            f'{run} fold {fold} has a different split or settings.')
                    epoch, score = history_peak(run / f'fold_{fold}_history.csv', cfg['epochs'])
                    exact_val = metrics(y[val], bundle['validation_probabilities'][index, val].argmax(1))['uar']
                    require(epoch == record['best_epoch'] and score == record['best_validation_uar']
                            and np.isclose(exact_val, score, atol=1e-12), f'{run} fold {fold} validation differs.')
                    checkpoint_path = run / f'fold_{fold}_checkpoint.pt'
                    fingerprint(checkpoint_path, files)
                    saved = torch.load(ROOT / checkpoint_path, map_location='cpu', weights_only=True)
                    training = ~(test | val)
                    frames = x[training][np.arange(x.shape[1])[None, :] < lengths[training, None]].astype(np.float64)
                    require(saved['epoch'] == epoch and saved['prosody_dim'] == 0
                            and np.allclose(saved['normalizer']['x_mean'], frames.mean(0), atol=1e-12)
                            and np.allclose(saved['normalizer']['x_std'], np.maximum(frames.std(0), 1e-6), atol=1e-12),
                            f'{run} fold {fold} checkpoint or training-only normalizer is inconsistent.')
            recomputed = metrics(y, probabilities.argmax(1))
            require(np.isclose(recomputed['uar'], read_json(run / 'metrics.json')['uar'], atol=1e-12),
                    f'{run} UAR differs from the archived result.')
            final_runs.append({'seed': seed, 'uar': recomputed['uar'], 'test_predictions': len(y),
                               'accuracy': recomputed['accuracy'], 'macro_f1': recomputed['macro_f1']})
    require(tuple(item['seed'] for item in final_runs) == EXPECTED_SEEDS, 'Baseline seed list differs.')
    values = np.array([record['uar'] for record in final_runs])
    print(f'Baseline selection audited: {len(selections)} folds, {len(final_runs)} seeds, mean {values.mean():.6f}',
          flush=True)
    return {'selection': selections, 'runs': final_runs, 'uar_mean': float(values.mean()),
            'uar_std': float(values.std())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'analysis/audit')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--waveform-samples', type=int, default=3)
    parser.add_argument('--repeat-run', type=Path, help='Compare a fresh CUDA run to the original three seeds.')
    parser.add_argument('--recomputed-wavlm', type=Path, help='Compare a new raw-audio WavLM cache.')
    parser.add_argument('--baseline-runs', type=Path, nargs='+', help='Audit completed validation-tuned baseline runs.')
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.waveform_samples <= 1440:
        parser.error('Use positive CPU threads and a waveform sample count between 0 and 1,440.')
    started = perf_counter()
    torch.set_num_threads(args.threads)
    files = {}
    for relative in (NOTEBOOK, AUDIO, ACOUSTIC_CACHE, SSL_CACHE, JOINT_CACHE, 'train.py',
                     'prepare.py', 'prepare_joint.py', 'ssl_features.py', 'verify_experiments.py'):
        fingerprint(relative, files)
    data, encoder_params = check_caches(files)
    splits = original_splits()
    tolerance = 0.001
    records = [record for run in RUNS for record in check_run(run, data, splits, files, tolerance)]
    require(tuple(record['seed'] for record in records) == EXPECTED_SEEDS, 'Expected three complete predeclared seed runs.')
    repeated = check_retrained(args.repeat_run, records, files) if args.repeat_run else []
    new_wavlm = check_recomputed_wavlm(args.recomputed_wavlm, files) if args.recomputed_wavlm else None
    baseline = check_baseline_reproduction(args.baseline_runs, data, splits, files) if args.baseline_runs else None
    waveforms = check_waveform_samples(args.waveform_samples, data[4])
    values = np.array([record['saved_scores_recomputed']['uar'] for record in records])
    report = {
        'status': 'pass', 'audit_time_utc': datetime.now(timezone.utc).isoformat(),
        'environment': current_environment(args.threads), 'elapsed_cpu_audit_seconds': perf_counter() - started,
        'sources': files, 'waveform_replay': waveforms, 'raw_wav_count': len(data[4]),
        'encoder_frozen_parameters': encoder_params, 'head_trainable_parameters': 121_028,
        'cpu_vs_recorded_score_tolerance': tolerance,
        'checkpoint_count': sum(len(record['folds']) for record in records),
        'fresh_cuda_training_comparison': repeated,
        'full_wavlm_reextraction_comparison': new_wavlm,
        'baseline_reproduction': baseline,
        'test_prediction_count': sum(fold['test_n'] for record in records for fold in record['folds']),
        'validation_prediction_count': sum(fold['validation_n'] for record in records for fold in record['folds']),
        'test_argmax_changes': sum(fold['replay_test']['changed_argmax'] for record in records for fold in record['folds']),
        'validation_argmax_changes': sum(fold['replay_validation']['changed_argmax'] for record in records
                                         for fold in record['folds']),
        'max_test_score_error': max(fold['replay_test']['max_score_error'] for record in records for fold in record['folds']),
        'pooled_uar_across_seeds_mean': float(values.mean()), 'pooled_uar_across_seeds_std': float(values.std()),
        'runs': records,
        'limitations': [
            'CPU replay runs inference only. It cannot establish that a historical training job ran on any particular device or verify historical utilization. CUDA provenance comes from retained run configs and code.',
            'SHA-256 fingerprints identify the inputs checked in this audit. They do not provide publisher signatures, earlier timestamps or independent evidence of when training occurred.',
            'The model audit checks the frozen encoder on recorded CPU spot samples. A full extraction comparison is recorded when a second raw-audio cache is supplied.',
            'Validation histories and checkpoints establish consistency with the implemented selection rule. A run log does not by itself prove that no outside experiment informed architecture choices.',
            'Logged fold durations include epoch training and validation and final inference, excluding fold setup, download and feature extraction. CPU replay is not a training benchmark.',
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    row_keys = ('seed', 'fold', 'test_n', 'validation_n', 'test_uar', 'test_argmax_changes',
                'validation_argmax_changes', 'max_test_score_error', 'max_validation_score_error', 'training_seconds')
    with (args.output / 'replay_folds.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(row_keys)
        for record in records:
            for fold in record['folds']:
                writer.writerow((record['seed'], fold['fold'], fold['test_n'], fold['validation_n'], fold['test_metrics']['uar'],
                                 fold['replay_test']['changed_argmax'], fold['replay_validation']['changed_argmax'],
                                 fold['replay_test']['max_score_error'], fold['replay_validation']['max_score_error'],
                                 fold['training_seconds']))
    print(f"PASS: {report['checkpoint_count']} checkpoints, {report['test_prediction_count']} test predictions, "
          f"means across seed UARs {values.mean():.6f}; saved {args.output / 'audit.json'}", flush=True)


if __name__ == '__main__':
    main()

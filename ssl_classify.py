"""Train speaker-disjoint classifiers on frozen WavLM and optional prosody."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from prosody_ablation import (
    TEST_ACTORS, VAL_ACTORS, VIEW_WEIGHTS, balance_probabilities, evaluate,
    feature_views, save_predictions, scaled_distances, uar,
)


LAYERS = ('layer_02', 'layer_04', 'layer_06', 'layer_08', 'layer_10', 'layer_12')
LAYER_WEIGHTS = {
    'early_middle': (0.20, 0.25, 0.35, 0.20, 0, 0),
    'middle': (0.0, 0.10, 0.30, 0.40, 0.20, 0),
    'middle_late': (0.0, 0, 0.10, 0.20, 0.40, 0.30),
    'all': (0.12, 0.14, 0.20, 0.24, 0.18, 0.12),
}
PROSODY_WEIGHTS = (0.00, 0.15, 0.30)
METHODS = ('wavlm_svm', 'wavlm_prosody_svm')


def load_data(acoustic_path, ssl_path):
    with np.load(acoustic_path, allow_pickle=False) as cache:
        names, actor, y = (cache[name] for name in ('names', 'actor', 'y'))
        prosody = feature_views(cache['x'], cache['lengths'], cache['prosody'], cache['prosody_names'])
    with np.load(ssl_path, allow_pickle=False) as cache:
        by_name = {name: index for index, name in enumerate(cache['names'])}
        if len(names) != 1440 or len(by_name) != 1440 or len(cache['names']) != 1440 or set(names) != set(by_name):
            raise ValueError('Acoustic and WavLM caches must identify the same 1,440 unique utterances.')
        order = np.asarray([by_name[name] for name in names])
        embeddings = [cache[layer][order].astype(np.float32, copy=False) for layer in LAYERS]
    if any(layer.shape != (len(names), 1536) or not np.isfinite(layer).all() for layer in embeddings):
        raise ValueError('Each WavLM layer must store 768 finite means and 768 finite standard deviations.')
    return names, actor, y, prosody, embeddings


def angular_distances(view, tr, va, te):
    """Fit variance-shrunk dimension scaling on the training speakers."""
    train = view[tr]
    center = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    variance = train.var(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.sqrt(variance + max(1e-8, 0.10 * np.median(variance)))
    transformed = []
    for rows in (tr, va, te):
        values = np.clip((view[rows] - center) / scale, -5, 5)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        transformed.append(values / np.maximum(norms, 1e-8))
    train, val, test = transformed
    distances = [np.clip(1.0 - values @ train.T, 0.0, 2.0) for values in (train, val, test)]
    median = float(np.median(distances[0]))
    if median > 0.0:
        for dist in distances:
            dist /= median
    return distances, {'center': center, 'scale': scale, 'distance_median': max(median, 1e-8)}


def ssl_distances(embeddings, tr, va, te):
    distances = ([], [], [])
    settings = {}
    for name, embedding in zip(LAYERS, embeddings, strict=True):
        mean_dist, mean_settings = angular_distances(embedding[:, :768], tr, va, te)
        std_dist, std_settings = angular_distances(embedding[:, 768:], tr, va, te)
        settings[name] = {'mean': mean_settings, 'std': std_settings}
        for output, mean, std in zip(distances, mean_dist, std_dist, strict=True):
            output.append(0.65 * mean + 0.35 * std)
    return distances, settings


def mix_distances(matrices, weights):
    total = np.zeros_like(matrices[0])
    for matrix, weight in zip(matrices, weights, strict=True):
        if weight:
            total += weight * matrix
    return total


def svm(cost, seed, probability=False):
    return SVC(C=cost, kernel='precomputed', class_weight='balanced',
               probability=probability, random_state=seed)


def select_wavlm(distances, y_train, y_val, seed):
    candidates = []
    for name, weights in LAYER_WEIGHTS.items():
        train_dist, val_dist = [mix_distances(matrices, weights) for matrices in distances[:2]]
        for gamma in (0.55, 1.30):
            k_train = np.exp(-gamma * train_dist)
            k_val = np.exp(-gamma * val_dist)
            for cost in (2.0, 8.0):
                model = svm(cost, seed).fit(k_train, y_train)
                candidates.append({'layers': name, 'gamma': gamma, 'cost': cost,
                                   'validation_uar': uar(y_val, model.predict(k_val))})
    best = max(candidates, key=lambda entry: entry['validation_uar'])
    return best, candidates


def score_hybrid(ssl, prosody, config, y_train, y_val, seed):
    candidates = []
    gamma, cost = config['gamma'], config['cost']
    for weight in PROSODY_WEIGHTS:
        k_train, k_val = [np.exp(-gamma * ((1 - weight) * a + weight * b))
                          for a, b in zip(ssl[:2], prosody[:2], strict=True)]
        model = svm(cost, seed).fit(k_train, y_train)
        candidates.append({'prosody_weight': weight, 'validation_uar': uar(y_val, model.predict(k_val))})
    return max(candidates, key=lambda entry: entry['validation_uar']), candidates


def predict_fold(ssl, prosody, config, weight, y_train, seed):
    gamma, cost = config['gamma'], config['cost']
    k_train, k_val, k_test = [np.exp(-gamma * ((1 - weight) * a + weight * b))
                              for a, b in zip(ssl, prosody, strict=True)]
    model = svm(cost, seed, probability=True).fit(k_train, y_train)
    prior = np.bincount(y_train, minlength=8) / len(y_train)
    scores = {
        'decision': [softmax(model.decision_function(k), axis=1) for k in (k_val, k_test)],
        'pairwise': [balance_probabilities(model.predict_proba(k), prior) for k in (k_val, k_test)],
    }
    return model, scores


def run(args):
    started = perf_counter()
    names, actor, y, prosody, embeddings = load_data(args.acoustic_features, args.ssl_features)
    args.output.mkdir(parents=True, exist_ok=True)
    fold_index = np.full(len(y), -1, dtype=np.int64)
    probabilities = {
        name: (np.zeros((len(y), 8)), np.full((len(TEST_ACTORS), len(y), 8), np.nan)) for name in METHODS
    }
    records = []
    for index, (test_actors, val_actors) in enumerate(zip(TEST_ACTORS, VAL_ACTORS, strict=True)):
        tr = np.flatnonzero(~np.isin(actor, (*test_actors, *val_actors)))
        va = np.flatnonzero(np.isin(actor, val_actors))
        te = np.flatnonzero(np.isin(actor, test_actors))
        if np.intersect1d(va, te).size or np.any(fold_index[te] >= 0):
            raise ValueError('The speaker split overlaps.')
        fold_index[te] = index
        y_train, y_val = y[tr], y[va]
        ssl, ssl_settings = ssl_distances(embeddings, tr, va, te)
        config, ssl_candidates = select_wavlm(ssl, y_train, y_val, args.seed)
        ssl = [mix_distances(matrices, LAYER_WEIGHTS[config['layers']]) for matrices in ssl]
        acoustic, _, acoustic_settings = scaled_distances(prosody, tr, va, te)
        acoustic = [mix_distances(matrices, VIEW_WEIGHTS['pitch_energy']) for matrices in acoustic]
        for settings in acoustic_settings.values():
            del settings['train']
        hybrid, hybrid_candidates = score_hybrid(ssl, acoustic, config, y_train, y_val, args.seed)
        record = {'fold': index + 1, 'validation_actors': val_actors, 'test_actors': test_actors,
                  'wavlm_settings': config, 'wavlm_candidates': ssl_candidates,
                  'hybrid_settings': hybrid, 'hybrid_candidates': hybrid_candidates, 'methods': {}}
        models = {}
        for name, weight in zip(METHODS, (0.0, hybrid['prosody_weight']), strict=True):
            model, scores = predict_fold(ssl, acoustic, config, weight, y_train, args.seed)
            score_options = {mode: uar(y_val, vals.argmax(axis=1)) for mode, (vals, _) in scores.items()}
            score_mode = max(score_options, key=score_options.get)
            val, test = scores[score_mode]
            probabilities[name][0][te] = test
            probabilities[name][1][index, va] = val
            record['methods'][name] = {'test': evaluate(y[te], test.argmax(axis=1)),
                                       'validation_uar': score_options[score_mode],
                                       'score_mode': score_mode, 'score_mode_validation': score_options,
                                       'support_vectors': int(model.n_support_.sum())}
            models[name] = {'estimator': model, 'score_mode': score_mode}
        state = {'wavlm_models': models, 'wavlm_transform': ssl_settings,
                 'prosody_transform': acoustic_settings, 'train_names': names[tr],
                 'train_labels': y_train, 'kernel_settings': config,
                 'hybrid_prosody_weight': hybrid['prosody_weight'], 'acoustic_features': str(args.acoustic_features),
                 'ssl_features': str(args.ssl_features)}
        joblib.dump(state, args.output / f'fold_{index + 1}.joblib', compress=3)
        records.append(record)
        scores = {name: round(record['methods'][name]['test']['uar'], 4) for name in METHODS}
        print(f'Fold {index + 1} complete {scores} ({perf_counter() - started:.1f}s)', flush=True)

    if np.any(fold_index < 0):
        raise ValueError('Some utterances received no held-out prediction.')
    output = {'seed': args.seed, 'elapsed_seconds': perf_counter() - started, 'layers': LAYERS,
              'folds': records, 'summary': {}}
    for name in METHODS:
        save_predictions(args.output / f'{name}_predictions.npz', names, actor, y, fold_index, probabilities[name])
        stats = evaluate(y, probabilities[name][0].argmax(axis=1))
        output['summary'][name] = stats
        print(f"{name} pooled UAR {stats['uar']:.4f}", flush=True)
    (args.output / 'metrics.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acoustic-features', type=Path, default=Path('features.npz'))
    parser.add_argument('--ssl-features', type=Path, default=Path('ssl_features.npz'))
    parser.add_argument('--output', type=Path, default=Path('results/ssl'))
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()

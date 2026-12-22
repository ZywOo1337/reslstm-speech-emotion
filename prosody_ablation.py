"""Speaker-held-out RAVDESS classification with pooled acoustics and prosody."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


TEST_ACTORS = [(2, 5, 14, 15, 16), (3, 6, 7, 13, 18), (10, 11, 12, 19, 20),
               (8, 17, 21, 23, 24), (1, 4, 9, 22)]
VAL_ACTORS = [(3, 6), (10, 11), (8, 17), (1, 14), (2, 5)]
CLASSES = np.arange(8)
VIEWS = ('timbre', 'chroma', 'pitch', 'energy', 'spectral', 'cepstral')
VIEW_WEIGHTS = {
    'mfcc_chroma': (0.92, 0.08, 0.00, 0.00, 0.00, 0.00),
    'balanced': (0.32, 0.05, 0.19, 0.19, 0.14, 0.11),
    'pitch_energy': (0.17, 0.02, 0.30, 0.28, 0.19, 0.04),
}
FUSION_WEIGHTS = (0.00, 0.15, 0.30, 0.50)
NEURAL_WEIGHTS = (0.00, 0.25, 0.50, 0.75, 1.00)


def frame_statistics(x, lengths):
    """Summarize an utterance's active region without across-utterance statistics."""
    timbre, chroma = [], []
    for utterance, length in zip(x, lengths, strict=True):
        speech = np.asarray(utterance[:length], dtype=np.float64)
        power = speech[:, 0]
        floor, peak = np.quantile(power, (0.12, 0.90))
        alive = np.flatnonzero(power >= floor + 0.28 * (peak - floor))
        # The first and last active frames delimit speech, retaining internal pauses.
        speech = speech[alive[0]:alive[-1] + 1]
        mfcc = speech[:, :34]
        coefficients = np.concatenate((
            np.mean(mfcc, axis=0),
            np.std(mfcc, axis=0),
            (np.quantile(mfcc, 0.90, axis=0) - np.quantile(mfcc, 0.10, axis=0)),
            np.std(np.diff(mfcc, axis=0, prepend=mfcc[:1]), axis=0),
            np.std(np.diff(mfcc, n=2, axis=0, prepend=np.repeat(mfcc[:1], 2, axis=0)), axis=0),
        ))
        first, last = np.array_split(mfcc[:, :14], (max(1, len(mfcc) // 2),))
        trend = (last.mean(axis=0) if len(last) else first.mean(axis=0)) - first.mean(axis=0)
        timbre.append(np.concatenate((coefficients, trend)))
        chroma.append(np.concatenate((speech[:, 34:].mean(axis=0), speech[:, 34:].std(axis=0))))
    return np.asarray(timbre, dtype=np.float32), np.asarray(chroma, dtype=np.float32)


def feature_views(x, lengths, prosody, prosody_names):
    timbre, chroma = frame_statistics(x, lengths)
    views = {'timbre': timbre, 'chroma': chroma}
    for name in VIEWS[2:]:
        mask = np.char.startswith(prosody_names.astype(str), name + '_')
        if not mask.any():
            raise ValueError(f'Prosody descriptors must include the {name}_ prefix.')
        views[name] = prosody[:, mask]
    if any(not np.isfinite(value).all() for value in views.values()):
        raise ValueError('The feature cache contains non-finite descriptors.')
    return views


def evaluate(y, pred):
    counts = confusion_matrix(y, pred, labels=CLASSES)
    recall = counts.diagonal() / counts.sum(axis=1)
    return {
        'uar': float(recall.mean()),
        'accuracy': float(np.mean(y == pred)),
        'macro_f1': float(f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0)),
        'recall': recall.tolist(),
        'confusion_matrix': counts.tolist(),
        'n': len(y),
    }


def scaled_distances(views, tr, va, te):
    dist_train, dist_val, dist_test = [], [], []
    transformed_train, transformed_val, transformed_test = [], [], []
    fitted = {}
    for name in VIEWS:
        view = views[name].astype(np.float64)
        scaler = StandardScaler().fit(view[tr])
        varying = scaler.var_ > 1e-12
        if not varying.any():
            raise ValueError(f'View {name} contains no variation in the training fold.')
        x_train, x_val, x_test = [np.clip(scaler.transform(view[ix])[:, varying], -5, 5)
                                  for ix in (tr, va, te)]
        dist = euclidean_distances(x_train, squared=True)
        median = float(np.median(dist))
        if median <= 0:
            median = 1.0
        dist_train.append(dist / median)
        dist_val.append(euclidean_distances(x_val, x_train, squared=True) / median)
        dist_test.append(euclidean_distances(x_test, x_train, squared=True) / median)
        transformed_train.append(x_train)
        transformed_val.append(x_val)
        transformed_test.append(x_test)
        fitted[name] = {'scaler': scaler, 'varying': varying, 'train': x_train, 'distance_median': median}
    return (dist_train, dist_val, dist_test), (transformed_train, transformed_val, transformed_test), fitted


def kernel(distances, weights, gamma):
    distance = np.zeros_like(distances[0])
    for dist, weight in zip(distances, weights, strict=True):
        if weight:
            distance += weight * dist
    return np.exp(-gamma * distance)


def uar(y, pred):
    counts = confusion_matrix(y, pred, labels=CLASSES)
    return float(np.mean(counts.diagonal() / counts.sum(axis=1)))


def choose_svc(dist_train, dist_val, y_train, y_val, view_choices, seed):
    candidates = []
    for name in view_choices:
        for gamma in (0.65, 1.5):
            k_train = kernel(dist_train, VIEW_WEIGHTS[name], gamma)
            k_val = kernel(dist_val, VIEW_WEIGHTS[name], gamma)
            for cost in (3.0, 12.0):
                svc = SVC(C=cost, kernel='precomputed', class_weight='balanced', random_state=seed)
                svc.fit(k_train, y_train)
                candidates.append({'view': name, 'gamma': gamma, 'cost': cost,
                                   'val_uar': uar(y_val, svc.predict(k_val))})
    best = max(candidates, key=lambda entry: entry['val_uar'])
    spec = SVC(C=best['cost'], kernel='precomputed', class_weight='balanced', probability=True,
               random_state=seed)
    spec.fit(kernel(dist_train, VIEW_WEIGHTS[best['view']], best['gamma']), y_train)
    return spec, best, candidates


def balance_probabilities(probabilities, prior):
    probabilities = probabilities / np.sqrt(prior)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def save_predictions(path, names, actor, y, fold, probabilities):
    test, val = probabilities
    np.savez_compressed(path, names=names, actor=actor, y=y, fold=fold,
                        test_probabilities=test, validation_probabilities=val, pred=test.argmax(axis=1))


def read_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        names, actor, y, fold = (data[key] for key in ('names', 'actor', 'y', 'fold'))
        test, val = (data[key] for key in ('test_probabilities', 'validation_probabilities'))
    if test.shape != (len(y), 8) or val.shape != (len(TEST_ACTORS), len(y), 8):
        raise ValueError(f'Invalid probability arrays in {path}.')
    for index, (test_actors, val_actors) in enumerate(zip(TEST_ACTORS, VAL_ACTORS, strict=True)):
        if not np.array_equal(fold == index, np.isin(actor, test_actors)):
            raise ValueError(f'Test folds differ from the paper in {path}.')
        included = np.isin(actor, val_actors)
        if not np.isnan(val[index, ~included]).all():
            raise ValueError(f'Found validation scores for other actors in {path}.')
        for scores in (test[fold == index], val[index, included]):
            if np.any(scores < 0) or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-5):
                raise ValueError(f'Invalid probability values in {path}.')
    return (names, actor, y, fold), (test, val)


def run_neural_fusion(args):
    reference, classic = read_predictions(args.classic_predictions)
    base_names, actor, y, fold = reference
    neural_predictions = []
    for path in args.neural_predictions:
        match, prediction = read_predictions(path)
        if not all(np.array_equal(a, b) for a, b in zip(reference, match, strict=True)):
            raise ValueError(f'Rows, actors, labels or test folds disagree between {args.classic_predictions} and {path}.')
        neural_predictions.append(prediction)
    neural = tuple(np.mean(part, axis=0) for part in zip(*neural_predictions, strict=True))
    test = np.zeros_like(classic[0])
    val = np.full_like(classic[1], np.nan)
    records = []
    for index, ids in enumerate(VAL_ACTORS):
        va = np.isin(actor, ids)
        te = fold == index
        weight_scores = {
            weight: uar(y[va], ((1 - weight) * classic[1][index, va] + weight * neural[1][index, va]).argmax(axis=1))
            for weight in NEURAL_WEIGHTS
        }
        # For equal validation UAR, prioritize the candidate closest to equal weighting.
        weight = max(weight_scores, key=lambda candidate: (weight_scores[candidate], -abs(candidate - 0.5)))
        test[te] = (1 - weight) * classic[0][te] + weight * neural[0][te]
        val[index, va] = (1 - weight) * classic[1][index, va] + weight * neural[1][index, va]
        records.append({'fold': index + 1, 'validation_actors': ids, 'test_actors': TEST_ACTORS[index],
                        'neural_weight': weight, 'validation_uar': weight_scores,
                        'classic_test': evaluate(y[te], classic[0][te].argmax(axis=1)),
                        'neural_test': evaluate(y[te], neural[0][te].argmax(axis=1)),
                        'fused_test': evaluate(y[te], test[te].argmax(axis=1))})
    summary = {name: evaluate(y, scores.argmax(axis=1)) for name, scores in
               (('classic', classic[0]), ('neural', neural[0]), ('fused', test))}
    output = {'classic_prediction_file': str(args.classic_predictions),
              'neural_prediction_files': [str(path) for path in args.neural_predictions],
              'folds': records, 'summary': summary}
    args.output.mkdir(parents=True, exist_ok=True)
    save_predictions(args.output / 'predictions.npz', base_names, actor, y, fold, (test, val))
    (args.output / 'metrics.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    for name, measures in summary.items():
        print(f"{name} pooled UAR {measures['uar']:.4f}", flush=True)


def run(args):
    started = perf_counter()
    with np.load(args.features, allow_pickle=False) as cache:
        actor = cache['actor'].astype(int)
        y = cache['y'].astype(int)
        names = cache['names'].astype(str)
        prosody_names = cache['prosody_names'].astype(str)
        views = feature_views(cache['x'], cache['lengths'].astype(int), cache['prosody'], prosody_names)
    if (len(y), len(np.unique(names))) != (1440, 1440) or not np.array_equal(np.unique(actor), np.arange(1, 25)):
        raise ValueError('The full RAVDESS audio-only speech corpus should contain 1,440 distinct files from 24 actors.')
    if not np.array_equal(np.unique(y), CLASSES):
        raise ValueError('RAVDESS labels must be class indices 0 through 7 in corpus order.')

    args.output.mkdir(parents=True, exist_ok=True)
    fold_index = np.full(len(y), -1, dtype=np.int64)
    methods = ('mfcc_chroma_svm', 'prosody_svm', 'prosody_tree', 'prosody_ensemble')
    probabilities = {
        name: (np.zeros((len(y), 8)), np.full((len(TEST_ACTORS), len(y), 8), np.nan)) for name in methods
    }
    fold_records = []
    for fold, (test_actors, val_actors) in enumerate(zip(TEST_ACTORS, VAL_ACTORS, strict=True)):
        tr = np.flatnonzero(~np.isin(actor, (*test_actors, *val_actors)))
        va, te = [np.flatnonzero(np.isin(actor, ids)) for ids in (val_actors, test_actors)]
        if np.intersect1d(va, te).size or np.any(fold_index[te] != -1):
            raise ValueError('The speaker split overlaps.')
        fold_index[te] = fold
        y_train, y_val = y[tr], y[va]
        prior = np.bincount(y_train, minlength=8) / len(y_train)
        distances, tree_views, fitted = scaled_distances(views, tr, va, te)
        dist_train, dist_val, dist_test = distances
        record = {'fold': fold + 1, 'test_actors': test_actors, 'validation_actors': val_actors,
                  'train_n': len(tr), 'validation_n': len(va), 'test_n': len(te), 'methods': {}}
        fitted_models = {}
        for name, view_choices in (('mfcc_chroma_svm', ('mfcc_chroma',)),
                                   ('prosody_svm', ('balanced', 'pitch_energy'))):
            model, config, candidates = choose_svc(dist_train, dist_val, y_train, y_val, view_choices, args.seed)
            weights, gamma = VIEW_WEIGHTS[config['view']], config['gamma']
            val_pred = balance_probabilities(model.predict_proba(kernel(dist_val, weights, gamma)), prior)
            test_pred = balance_probabilities(model.predict_proba(kernel(dist_test, weights, gamma)), prior)
            probabilities[name][0][te] = test_pred
            probabilities[name][1][fold, va] = val_pred
            record['methods'][name] = {'selected': config, 'candidates': candidates,
                                       'final_val_uar': uar(y_val, val_pred.argmax(axis=1)),
                                       'test': evaluate(y[te], test_pred.argmax(axis=1)),
                                       'support_vectors': int(model.n_support_.sum())}
            fitted_models[name] = {'model': model, 'weights': weights, 'gamma': gamma}

        z_train, z_val, z_test = [np.concatenate(parts, axis=1) for parts in tree_views]
        tree = ExtraTreesClassifier(n_estimators=320, max_features=0.40, min_samples_leaf=2,
                                    class_weight='balanced', random_state=args.seed, n_jobs=args.threads)
        tree.fit(z_train, y_train)
        tree_val, tree_test = [balance_probabilities(tree.predict_proba(z), prior) for z in (z_val, z_test)]
        probabilities['prosody_tree'][0][te] = tree_test
        probabilities['prosody_tree'][1][fold, va] = tree_val
        record['methods']['prosody_tree'] = {'final_val_uar': uar(y_val, tree_val.argmax(axis=1)),
                                            'test': evaluate(y[te], tree_test.argmax(axis=1))}
        svm_test = probabilities['prosody_svm'][0][te]
        svm_val = probabilities['prosody_svm'][1][fold, va]
        weight_scores = {weight: uar(y_val, ((1 - weight) * svm_val + weight * tree_val).argmax(axis=1))
                         for weight in FUSION_WEIGHTS}
        tree_weight = max(weight_scores, key=weight_scores.get)
        ens_test = (1 - tree_weight) * svm_test + tree_weight * tree_test
        ens_val = (1 - tree_weight) * svm_val + tree_weight * tree_val
        probabilities['prosody_ensemble'][0][te] = ens_test
        probabilities['prosody_ensemble'][1][fold, va] = ens_val
        record['methods']['prosody_ensemble'] = {'tree_weight': tree_weight, 'validation_scores': weight_scores,
                                                'final_val_uar': weight_scores[tree_weight],
                                                'test': evaluate(y[te], ens_test.argmax(axis=1))}
        joblib.dump({'views': fitted, 'models': fitted_models, 'tree': tree, 'tree_weight': tree_weight,
                     'training_prior': prior, 'prosody_names': prosody_names},
                    args.output / f'fold_{fold + 1}.joblib', compress=3)
        fold_records.append(record)
        scores = {name: round(record['methods'][name]['test']['uar'], 4) for name in methods}
        print(f'Fold {fold + 1} complete {scores} ({perf_counter() - started:.1f}s)', flush=True)

    if np.any(fold_index == -1):
        raise ValueError('Some utterances received no held-out prediction.')
    output = {'seed': args.seed, 'elapsed_seconds': perf_counter() - started, 'views': VIEWS,
              'folds': fold_records, 'summary': {}}
    for name in methods:
        test = probabilities[name][0]
        save_predictions(args.output / f'{name}_predictions.npz', names, actor, y, fold_index, probabilities[name])
        measures = evaluate(y, test.argmax(axis=1))
        per_fold = [record['methods'][name]['test']['uar'] for record in fold_records]
        measures['mean_fold_uar'] = float(np.mean(per_fold))
        measures['std_fold_uar'] = float(np.std(per_fold, ddof=1))
        output['summary'][name] = measures
    (args.output / 'metrics.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    for name, measurements in output['summary'].items():
        print(f"{name} mean-fold UAR {measurements['mean_fold_uar']:.4f}, "
              f"pooled UAR {measurements['uar']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=Path('features.npz'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--neural-predictions', type=Path, nargs='+', help='Fuse one or more existing neural runs.')
    parser.add_argument('--classic-predictions', type=Path,
                        default=Path('results/prosody/prosody_ensemble_predictions.npz'))
    args = parser.parse_args()
    if args.neural_predictions:
        args.output = args.output or Path('results/fusion')
        run_neural_fusion(args)
        return
    args.output = args.output or Path('results/prosody')
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()

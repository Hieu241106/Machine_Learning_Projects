"""Data splitting and model selection in NumPy: stratified train/test split, stratified k-fold,
and a grid search that maximises the cross-validated F1 of the spam class."""
import itertools

import numpy as np

from model.features import FeatureBuilder
from model.metrics import f1


def take(data, idx):
    """Select rows `idx` from a dict of columns (numpy arrays or lists)."""
    idx = np.asarray(idx)
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in data.items()}


def stratified_split(y, test_size=0.2, seed=42):
    """Return (train_idx, test_idx) keeping the class proportions."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_test = int(round(test_size * len(idx)))
        te.append(idx[:n_test]); tr.append(idx[n_test:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def stratified_kfold(y, k=5, seed=42):
    """List of (train_idx, val_idx) pairs; each fold keeps the class proportions."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        for i, part in enumerate(np.array_split(rng.permutation(np.flatnonzero(y == c)), k)):
            folds[i].append(part)
    folds = [np.sort(np.concatenate(f)) for f in folds]
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]


def representation(model, X, B):
    """Models declare which view they consume: 'dense' (TF-IDF matrix) or 'binary' (tree features)."""
    return B if model.representation == "binary" else X


def build_fold_cache(data, y, folds):
    """Fit the feature builder on each training fold only (no leakage) and cache the matrices."""
    cache = []
    for tr, va in folds:
        fb = FeatureBuilder().fit(take(data, tr))
        Xtr, Btr = fb.transform_both(take(data, tr))
        Xva, Bva = fb.transform_both(take(data, va))
        cache.append((Xtr, Btr, y[tr], Xva, Bva, y[va]))
    return cache


def grid_search(module, cache, seed=42, verbose=True):
    """Try every parameter combination of module.PARAM_GRID; score = mean F1 over the folds.
    Returns (best_params, best_score)."""
    keys = list(module.PARAM_GRID)
    best_params, best_score = None, -1.0
    for values in itertools.product(*(module.PARAM_GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        scores = []
        for Xtr, Btr, ytr, Xva, Bva, yva in cache:
            model = module.build_model(seed, **params)
            model.fit(representation(model, Xtr, Btr), ytr)
            scores.append(f1(yva, model.predict(representation(model, Xva, Bva))))
        score = float(np.mean(scores))
        if verbose:
            print(f"    {params} -> CV F1 {score:.4f}", flush=True)
        if score > best_score:
            best_params, best_score = params, score
    return best_params, best_score

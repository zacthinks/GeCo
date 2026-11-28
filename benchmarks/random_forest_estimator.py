"""Reproduce the estimator-level random forest workload (no project I/O).

The candidate list and sklearn arguments mirror the random_forest registry.
Run with python benchmarks/random_forest_estimator.py.
"""
import json
import platform
import time

import numpy as np
from scipy import sparse
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

BASE = (8, 1, "sqrt")
CANDIDATES = [
    BASE, (4, 1, "sqrt"), (4, 4, 0.5), (8, 2, "log2"),
    (8, 4, None), (16, 1, 0.5), (16, 2, "sqrt"),
    (None, 1, None), (None, 4, "log2"),
]


def fit(x, y, config):
    depth, leaf, features = config
    return RandomForestClassifier(
        n_estimators=100, max_depth=depth, min_samples_leaf=leaf,
        max_features=features, class_weight="balanced", random_state=0,
        n_jobs=1,
    ).fit(x, y)


def score(model, x):
    p = model.predict_proba(x)[:, list(model.classes_).index(1)]
    return p, p >= 0.5, 1 - np.minimum(1, 2 * np.abs(p - 0.5))


def main():
    print(json.dumps(dict(python=platform.python_version(), sklearn=sklearn_version,
                          cpu=platform.processor(), machine=platform.machine())), flush=True)
    for kind in ("dense", "sparse"):
        rng = np.random.default_rng(2026)
        n, labels = 10000, 200
        if kind == "dense":
            x = rng.normal(size=(n, 256)).astype(np.float32)
            signal = x[:labels, 0] * x[:labels, 1]
        else:
            x = sparse.random(n, 4000, density=0.01, format="csr",
                              random_state=rng, dtype=np.float32)
            signal = np.asarray(x[:labels, :100].sum(axis=1)).ravel()
        y = (signal > np.median(signal)).astype(int)
        train = x[:labels]
        for tune in (False, True):
            start = time.perf_counter()
            selected, cv_fits = BASE, 0
            if tune:
                folds = list(StratifiedKFold(n_splits=5, shuffle=True,
                                           random_state=0).split(train, y))
                results = []
                for candidate in CANDIDATES:
                    losses = []
                    for tr, va in folds:
                        model = fit(train[tr], y[tr], candidate)
                        cv_fits += 1
                        losses.append(log_loss(y[va], score(model, train[va])[0], labels=[0, 1]))
                    results.append(np.mean(losses))
                selected = CANDIDATES[int(np.argmin(results))]
            cv = time.perf_counter() - start
            start = time.perf_counter()
            model = fit(train, y, selected)
            final = time.perf_counter() - start
            start = time.perf_counter()
            p, _, _ = score(model, x)
            scoring = time.perf_counter() - start
            assert np.all(np.isfinite(p))
            print(json.dumps(dict(
                kind=kind, shape=x.shape, labels=labels,
                class_counts=np.bincount(y).tolist(), tune=tune,
                cv_fits=cv_fits, final_fits=1, cv_seconds=round(cv, 4),
                final_fit_seconds=round(final, 4), corpus_score_seconds=round(scoring, 4),
                selected=selected,
            )), flush=True)


if __name__ == "__main__":
    main()

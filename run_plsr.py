# run_plsr.py
# Description: Plain multi-response PLSR on the same 148 spectra, preprocessing and nested group-wise validation as PLSR-SVR and ANN.
#              For each test part, inner 5-fold group cross-validation chooses the number of PLS components, then one model is fitted
#              on all the training spectra. The test part is never used to choose the components.
#              Test schemes: repeated 5-fold (main result) and leave-one-composition-out, on the same parts as the other models.
# Usage: python run_plsr.py [--repeats N] [--data PATH] [--n-jobs N]

import argparse
import os
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shared import KFOLD, LOCO, group_kfold_sets, held_out_sets, inner_folds, load_spectra, mean_target_rmse, pooled_predictions, score, write_results

OUTPUT_DIR = "./Output/PLSR"
PREDICTIONS = "./Output/Predictions/plsr_held_out_predictions.npz"
COMPONENTS = list(range(1, 16))


class NthDerivative(BaseEstimator, TransformerMixin):
    """Discrete n-th derivative along the spectral axis, preserving length by prepending the first value."""
    def __init__(self, n=1, axis=1):
        self.n = n
        self.axis = axis
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        Xd = np.asarray(X, dtype=np.float32)
        for _ in range(self.n):
            first = np.take(Xd, [0], axis=self.axis)
            Xd = np.diff(Xd, axis=self.axis, prepend=first)
        return Xd.astype(np.float32)


class SafeStandardScaler(BaseEstimator, TransformerMixin):
    """Autoscale the three concentrations while protecting constant columns."""
    def fit(self, Y, *_):
        Y = np.asarray(Y, dtype=np.float32)
        self.mean_ = Y.mean(axis=0).astype(np.float32)
        self.scale_ = Y.std(axis=0, ddof=0).astype(np.float32)
        self.scale_[self.scale_ < 1e-12] = np.float32(1.0)
        return self
    def transform(self, Y):
        Y = np.asarray(Y, dtype=np.float32)
        return ((Y - self.mean_) / self.scale_).astype(np.float32)
    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=np.float32)
        return (Z * self.scale_ + self.mean_).astype(np.float32)


def make_model(n_components):
    """First derivative, autoscaled profiles and concentrations, followed by multi-response PLSR."""
    reg = TransformedTargetRegressor(regressor=PLSRegression(n_components=n_components, scale=False), transformer=SafeStandardScaler(), check_inverse=False)
    return Pipeline([("xderiv", NthDerivative(n=1)), ("xscale", StandardScaler()), ("reg", reg)])


def choose_components(X, Y, tr):
    """Choose components by the mean per-compound RMSE over inner group folds of the training spectra."""
    curve = np.zeros(len(COMPONENTS))
    for fold_tr, fold_va in inner_folds(Y[tr]):
        for c, n in enumerate(COMPONENTS):
            model = make_model(n).fit(X[tr[fold_tr]], Y[tr[fold_tr]])
            curve[c] += mean_target_rmse(Y[tr[fold_va]], model.predict(X[tr[fold_va]]))
    return COMPONENTS[int(np.argmin(curve))]


def select_and_fit_job(X, Y, tr, ts):
    """Select components inside the training part, refit, and return train/test predictions and the choice."""
    best = choose_components(X, Y, tr)
    model = make_model(best).fit(X[tr], Y[tr])
    return model.predict(X[tr]), model.predict(X[ts]), best


def pool_each(Y, partitions, predictions):
    """Pool held-out predictions in spectrum order, once per outer fold assignment."""
    pooled, start = [], 0
    for partition in partitions:
        pooled.append(pooled_predictions(Y, partition, predictions[start:start + len(partition)]))
        start += len(partition)
    return np.asarray(pooled)


def main():
    parser = argparse.ArgumentParser(description="Plain PLSR with components chosen by inner group cross-validation.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--repeats", type=int, default=10, help="Random fold assignments for the 5-fold test scheme")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    args = parser.parse_args()
    # 
    X, Y, _ = load_spectra(args.data)
    runner = Parallel(n_jobs=args.n_jobs)
    results = {}
    saved = dict(Y=Y)
    for name, partitions in [(KFOLD, [group_kfold_sets(Y, seed) for seed in range(args.repeats)]), (LOCO, [held_out_sets(Y)])]:
        flat = [pair for partition in partitions for pair in partition]
        fits = runner(delayed(select_and_fit_job)(X, Y, tr, ts) for tr, ts in flat)
        predictions = pool_each(Y, partitions, [fit[1] for fit in fits])
        scores = np.asarray([score(Y, prediction) for prediction in predictions])
        chosen = [fit[2] for fit in fits]
        print(f"{name} | components: median {np.median(chosen):g}, range {min(chosen)}-{max(chosen)} | test RMSE {np.round(scores.mean(0), 2)} SD {np.round(scores.std(0), 2)}")
        results[name] = dict(chosen_components=chosen, per_partition=scores.tolist(), train_rmse=np.mean([score(Y[tr], fit[0]) for (tr, _), fit in zip(flat, fits)], axis=0).tolist())
        saved[name] = predictions
    write_results(OUTPUT_DIR, results)
    os.makedirs(os.path.dirname(PREDICTIONS), exist_ok=True)
    np.savez(PREDICTIONS, **saved)
    print("Saved to", OUTPUT_DIR, "and", PREDICTIONS)


if __name__ == "__main__":
    main()

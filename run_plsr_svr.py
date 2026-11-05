# run_plsr_svr.py
# Description: PLSR-SVR, the main model, on the 148 spectra: first derivative, autoscaled spectra and concentrations, PLS scores
#              and one default RBF SVR per compound, as in the July 2025 script.
#              For each test part, inner 5-fold group cross-validation picks the number of PLS components, then one model is fitted
#              on all the training spectra. The test part is never used to choose the components.
#              Test schemes: repeated 5-fold (main result) and leave-one-composition-out, on the same parts as run_ann.py.
#              With --align, peak alignment is fitted inside every training part and written to its own folder.
# Usage: python run_plsr_svr.py [--align] [--repeats N] [--data PATH] [--n-jobs N]

import argparse
import os
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from modeling import NthDerivative, SafeStandardScaler
from peak_alignment import load_potentials
from shared import KFOLD, LOCO, alignment_steps, group_kfold_sets, held_out_sets, inner_folds, load_spectra, mean_target_rmse, pooled_predictions, score, write_results

OUTPUT_DIR = "./Output/PLSR-SVR"
COMPONENTS = list(range(1, 16))


class PLSScores(BaseEstimator, TransformerMixin):
    """PLS2 latent scores as a transformer; PLSRegression.fit_transform returns a tuple when y is given."""
    def __init__(self, n_components=5):
        self.n_components = n_components
    def fit(self, X, y):
        self.pls_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, y)
        return self
    def transform(self, X):
        return self.pls_.transform(X)


def make_model(n_components, potentials, align):
    regressor = Pipeline([("pls", PLSScores(n_components)), ("scores", StandardScaler()), ("svr", MultiOutputRegressor(SVR(kernel="rbf")))])
    reg = TransformedTargetRegressor(regressor=regressor, transformer=SafeStandardScaler(), check_inverse=False)
    return Pipeline(alignment_steps(potentials, align) + [("xderiv", NthDerivative(n=1)), ("xscale", StandardScaler()), ("reg", reg)])


def choose_components(X, Y, tr, potentials, align):
    """The number of components with the lowest error over inner folds of the training spectra."""
    curve = np.zeros(len(COMPONENTS))
    for fold_tr, fold_va in inner_folds(Y[tr]):
        for c, n in enumerate(COMPONENTS):
            model = make_model(n, potentials, align).fit(X[tr[fold_tr]], Y[tr[fold_tr]])
            curve[c] += mean_target_rmse(Y[tr[fold_va]], model.predict(X[tr[fold_va]]))
    return COMPONENTS[int(np.argmin(curve))]


def select_and_fit_job(X, Y, tr, ts, potentials, align):
    """Choose the components, then fit once on all the training spectra; returns training predictions, test predictions and the choice."""
    best = choose_components(X, Y, tr, potentials, align)
    model = make_model(best, potentials, align).fit(X[tr], Y[tr])
    return model.predict(X[tr]), model.predict(X[ts]), best


def main():
    parser = argparse.ArgumentParser(description="PLSR-SVR with components chosen by inner cross-validation.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--align", action="store_true", help="Apply peak alignment before the first derivative")
    parser.add_argument("--repeats", type=int, default=10, help="Random fold assignments for the 5-fold test scheme")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    potentials = load_potentials(args.data)
    runner = Parallel(n_jobs=args.n_jobs)
    results = {}
    for name, partitions in [(KFOLD, [group_kfold_sets(Y, seed) for seed in range(args.repeats)]), (LOCO, [held_out_sets(Y)])]:
        flat = [pair for partition in partitions for pair in partition]
        fits = runner(delayed(select_and_fit_job)(X, Y, tr, ts, potentials, args.align) for tr, ts in flat)
        chosen = [fit[2] for fit in fits]
        scores, start = [], 0
        for partition in partitions:
            scores.append(score(Y, pooled_predictions(Y, partition, [fit[1] for fit in fits[start:start + len(partition)]])))
            start += len(partition)
        scores = np.asarray(scores)
        print(f"{name} | components: median {int(np.median(chosen))}, range {min(chosen)}-{max(chosen)} | test RMSE {np.round(scores.mean(0), 2)} SD {np.round(scores.std(0), 2)}")
        results[name] = dict(chosen_components=chosen, per_partition=scores.tolist(), train_rmse=np.mean([score(Y[tr], fit[0]) for (tr, _), fit in zip(flat, fits)], axis=0).tolist())
    output_dir = os.path.join(OUTPUT_DIR, "alignment") if args.align else OUTPUT_DIR
    write_results(output_dir, results)
    print("Saved to", output_dir)


if __name__ == "__main__":
    main()

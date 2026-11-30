"""Evaluate standalone RBF–SVR on the same held-out compositions as the PLS models."""

import argparse

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from run_plsr import NthDerivative, SafeStandardScaler
from shared import (
    KFOLD, LOCO, TARGETS, group_kfold_sets, held_out_sets, load_spectra,
    pooled_predictions, score, write_results,
)

OUTPUT_DIR = "./Output/SVR"


def make_model():
    return make_pipeline(
        NthDerivative(n=1),
        StandardScaler(),
        TransformedTargetRegressor(
            regressor=MultiOutputRegressor(SVR(kernel="rbf")),
            transformer=SafeStandardScaler(),
            check_inverse=False,
        ),
    )


def held_out_rmse(X, Y, folds):
    """Fit the fixed model on each training fold and score the pooled predictions."""
    predictions = []
    for train, test in folds:
        model = make_model().fit(X[train], Y[train])
        predictions.append(model.predict(X[test]))
    return score(Y, pooled_predictions(Y, folds, predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--repeats", type=int, default=10, help="Random five-fold assignments (default: 10)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    X, Y, _ = load_spectra(args.data)
    repeated = np.array([
        held_out_rmse(X, Y, group_kfold_sets(Y, seed)) for seed in range(args.repeats)
    ])
    loco = held_out_rmse(X, Y, held_out_sets(Y))
    write_results(OUTPUT_DIR, {
        KFOLD: {"per_partition": repeated.tolist()},
        LOCO: {"per_partition": [loco.tolist()]},
    })
    print("Test RMSE (µM) for", ", ".join(TARGETS))
    print(f"{KFOLD}: mean {repeated.mean(axis=0).round(1)}, SD {repeated.std(axis=0).round(1)}")
    print(f"{LOCO}: {loco.round(1)}")
    print("Saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()

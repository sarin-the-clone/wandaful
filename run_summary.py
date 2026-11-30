# run_summary.py
# Description: The numbers reported in the manuscript, computed from the saved held-out predictions without fitting any model:
#              test RMSE, R2, the error of always predicting the training mean, median residuals per concentration level,
#              and the 95% interval of the difference between the models, resampling whole compositions.
#              Needs the results of run_predictions.py, and writes them to Output/Summary.json.
# Usage: python run_summary.py [--data PATH]

import argparse
import json
import os
import numpy as np

from shared import KFOLD, LOCO, TARGETS, composition_groups, group_kfold_sets, load_spectra, pooled_predictions, score

PREDICTIONS = "./Output/Predictions/held_out_predictions.npz"
OUTPUT = "./Output/Summary.json"
MODELS = ["PLSR-SVR", "PLSR", "ANN"]
RESAMPLES = 4000


def r_squared(Y, P):
    """Coefficient of determination per compound, for one set of held-out predictions."""
    return 1 - ((Y - np.clip(P, 0.0, 100.0)) ** 2).sum(axis=0) / ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)


def median_residuals(Y, P):
    """Median of true minus predicted per concentration level; 50, 50.5 and 51 µM form one level, as in the figures."""
    medians = {}
    for k, compound in enumerate(TARGETS):
        merged = np.where((Y[:, k] > 40) & (Y[:, k] < 95), 50.0, Y[:, k])
        medians[compound] = {f"{level:g}": float(np.median(Y[merged == level, k][None] - np.clip(P[:, merged == level, k], 0.0, 100.0))) for level in np.unique(merged)}
    return medians


def difference_interval(Y, A, B):
    """95% interval of the mean difference in RMSE over the fold assignments, A minus B, resampling whole compositions."""
    groups = composition_groups(Y)
    index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.RandomState(0)
    differences = []
    for _ in range(RESAMPLES):
        rows = np.concatenate([index[g] for g in rng.randint(0, len(index), len(index))])
        differences.append(np.mean([score(Y[rows], a[rows]) - score(Y[rows], b[rows]) for a, b in zip(A, B)], axis=0))
    return np.percentile(differences, [2.5, 97.5], axis=0)


def main():
    parser = argparse.ArgumentParser(description="The numbers reported in the manuscript.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    args = parser.parse_args()
    #
    _, Y, _ = load_spectra(args.data)
    predictions = np.load(PREDICTIONS)
    if not np.array_equal(predictions["Y"], Y):
        raise ValueError("The saved predictions do not cover these spectra.")
    assignments = [group_kfold_sets(Y, seed) for seed in range(10)]
    summary = dict(compounds=TARGETS, always_predicting_training_mean=np.mean([score(Y, pooled_predictions(Y, partition, [np.tile(Y[tr].mean(axis=0), (len(ts), 1)) for tr, ts in partition])) for partition in assignments], axis=0).tolist())
    for align in ["none", "alignment"]:
        for scheme in [KFOLD, LOCO]:
            setup = f"{align}|{scheme}"
            models = MODELS if align == "none" else ["PLSR-SVR", "ANN"]
            for model in models:
                P = predictions[f"{model}|{setup}"]
                scores = np.array([score(Y, p) for p in P])
                summary[f"{model}|{setup}"] = dict(rmse_mean=scores.mean(axis=0).tolist(), rmse_sd=scores.std(axis=0).tolist(), r2_mean=np.mean([r_squared(Y, p) for p in P], axis=0).tolist())
                print(f"{model:9}| {setup:38}| RMSE {np.round(scores.mean(axis=0), 1)} SD {np.round(scores.std(axis=0), 1)} R2 {np.round(summary[f'{model}|{setup}']['r2_mean'], 2)}")
            for model in models[1:]:
                interval = difference_interval(Y, predictions[f"{model}|{setup}"], predictions[f"PLSR-SVR|{setup}"])
                summary[f"{model} minus PLSR-SVR|{setup}"] = interval.tolist()
                print(f"{model} minus PLSR-SVR, 95% interval | {setup} | low {np.round(interval[0], 1)} high {np.round(interval[1], 1)}")
    summary["median_residuals"] = {model: median_residuals(Y, predictions[f"{model}|none|{KFOLD}"]) for model in MODELS}
    print("Always predicting the training mean:", np.round(summary["always_predicting_training_mean"], 1))
    print("Median residuals, PLSR-SVR:", {compound: {level: round(value, 1) for level, value in levels.items()} for compound, levels in summary["median_residuals"]["PLSR-SVR"].items()})
    with open(OUTPUT + ".tmp", "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(OUTPUT + ".tmp", OUTPUT)
    print("Saved to", OUTPUT)


if __name__ == "__main__":
    main()

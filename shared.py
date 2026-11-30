# shared.py
# Description: Data, fold assignments and scores shared by both models, so that only the model differs.

import csv
import json
import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from peak_alignment import FIRST_CHANNEL, PeakAligner

TARGETS = ["DCF", "UA", "AA"]
FOLDS = 5
STRAT_BINS = (-np.inf, 5, 40, np.inf)
KFOLD = f"{FOLDS}-fold group"
LOCO = "leave-one-composition-out"


def rmse(true, pred, axis=0):
    """Root mean squared error, kept here so the chemometric scripts do not require the ANN dependencies."""
    true = np.asarray(true, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    return np.sqrt(np.mean((true - pred) ** 2, axis=axis))


def load_spectra(path):
    """The 148 distinct spectra, their concentrations and their rows in the file; exact copies of an earlier row are dropped."""
    data = loadmat(path)
    raw = np.vstack((data["Xtr"][0, 0]["data"], data["Xts"][0, 0]["data"]))
    Y = np.vstack((data["Ytr"], data["Yts"])).astype("float32")
    seen, rows = set(), []
    for i, row in enumerate(raw):
        key = row.tobytes()
        if key not in seen:
            rows.append(i)
        seen.add(key)
    rows = np.asarray(rows)
    return raw[rows, FIRST_CHANNEL:].astype("float32"), Y[rows], rows


def composition_groups(Y):
    """Spectra with identical concentrations share a group, even when labelled as different mixtures."""
    _, groups = np.unique(np.round(Y, 3), axis=0, return_inverse=True)
    return np.ravel(groups)


def stratification_labels(Y, bins):
    """Bin each compound and combine the three bins into a single label."""
    edges = np.array(bins, dtype=np.float32)
    n_bins = len(bins) - 1
    Y_binned = np.digitize(Y, edges) - 1
    return Y_binned[:, 1] * (n_bins**2) + Y_binned[:, 2] * n_bins + Y_binned[:, 0]


def held_out_sets(Y):
    """One (training rows, held-out rows) pair per composition, with training rows shuffled because the network's batches follow row order."""
    groups = composition_groups(Y)
    rows = np.arange(len(Y))
    rng = np.random.RandomState(0)
    return [(rng.permutation(rows[groups != g]), rows[groups == g]) for g in np.unique(groups)]


def group_kfold_sets(Y, seed):
    """Stratified group folds as (training rows, held-out rows), with training rows shuffled."""
    rng = np.random.RandomState(seed)
    groups, labels = composition_groups(Y), stratification_labels(Y, STRAT_BINS)
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(np.arange(len(Y)), labels, groups)
    return [(rng.permutation(tr), ts) for tr, ts in folds]


def inner_folds(Y):
    """The inner 5-fold group cross-validation that chooses the PLS components or the ANN epochs."""
    return GroupKFold(n_splits=FOLDS).split(np.zeros(len(Y)), Y, composition_groups(Y))


def alignment_steps(potentials, align):
    """Alignment comes first, then the first derivative, as in the manuscript's Methods."""
    return [("align", PeakAligner(potentials))] if align else []


def mean_target_rmse(Y_true, Y_pred):
    """Mean of the per-compound RMSEs, the criterion of the inner folds."""
    return float(np.mean(rmse(Y_true, Y_pred, 0)))


def score(Y_true, Y_pred):
    """Test RMSE per compound. Predictions are clipped to 0-100 µM, the calibrated range."""
    return rmse(Y_true, np.clip(Y_pred, 0.0, 100.0), 0).astype(float)


def pooled_predictions(Y, partition, predictions):
    """Predictions in the order of the spectra, each made while that spectrum was held out; not clipped."""
    pooled = np.zeros((len(Y), Y.shape[1]))
    for (_, ts), pred in zip(partition, predictions):
        pooled[ts] = pred
    return pooled


def write_results(output_dir, results):
    """Save the results and a table of the test RMSE per scheme and compound."""
    os.makedirs(output_dir, exist_ok=True)
    # Files are replaced, not rewritten: on the SMB share a rewrite to a shorter length leaves null bytes at the end.
    temporary = os.path.join(output_dir, "results.json.tmp")
    with open(temporary, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(temporary, os.path.join(output_dir, "results.json"))
    rows = []
    for scheme, result in results.items():
        scores = np.asarray(result["per_partition"])
        for j, target in enumerate(TARGETS):
            rows.append(dict(scheme=scheme, compound=target, test_rmse=scores[:, j].mean(), sd=scores[:, j].std(), partitions=len(scores)))
    temporary = os.path.join(output_dir, "summary.tmp")
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, os.path.join(output_dir, "Test RMSE summary.csv"))

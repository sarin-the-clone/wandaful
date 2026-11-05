# run_learning_curve.py
# Description: Error against the number of training compositions, on the 148 spectra without alignment, on the same subsets for both models.
#              Each composition is held out in turn, and the model trains on a random subset of the other compositions, with inner
#              5-fold cross-validation choosing the components or the epochs on that subset. Subsets are nested within a draw.
#              With all 47 other compositions the curve ends at the leave-one-composition-out score, so that point is fitted once,
#              with the saved epochs and seeds for the ANN. Results are saved after each point, and a rerun continues from there.
#              With --ua-by-aa, PLSR-SVR's UA error is split by AA level on the same subsets, to show which extra compositions help.
# Usage: python run_learning_curve.py --model {PLSR-SVR,ANN} [--ua-by-aa] [--draws N] [--data PATH] [--n-jobs N] [--device DEVICE]

import argparse
import json
import os
import time
import numpy as np
from joblib import Parallel, delayed

from run_ann import LOCO_SEEDS, MAX_EPOCHS, OUTPUT_DIR as ANN_DIR, fit_all
from run_plsr_svr import select_and_fit_job
from shared import LOCO, composition_groups, held_out_sets, load_spectra, pooled_predictions, score

OUTPUT_DIR = "./Output/Learning curves"
SIZES = [10, 15, 20, 25, 30, 35, 40, 47]
DRAWS = 3
SEED = 0
ANN_SEEDS = 9000000


def training_subsets(Y, draws):
    """For each draw and held-out composition, nested random subsets of the other compositions as (training rows, held-out rows)."""
    groups = composition_groups(Y)
    rng = np.random.RandomState(SEED)
    subsets = {}
    for draw in range(draws):
        for j, (tr, ts) in enumerate(held_out_sets(Y)):
            order = rng.permutation(np.unique(groups[tr]))
            for size in SIZES:
                subsets[draw, size, j] = (tr[np.isin(groups[tr], order[:size])], ts)
    return subsets


def fit_point(model, X, Y, pairs, draw, s, device, runner):
    """Training predictions, held-out predictions and the choice for every held-out composition at one training size."""
    if model == "PLSR-SVR":
        return runner(delayed(select_and_fit_job)(X, Y, tr, ts, None, False) for tr, ts in pairs)
    if SIZES[s] == SIZES[-1]:
        with open(os.path.join(ANN_DIR, "results.json")) as f:
            epochs = json.load(f)[LOCO]["chosen_epochs"]
        fits, chosen = fit_all(X, Y, pairs, LOCO_SEEDS, None, False, MAX_EPOCHS, device, runner, epochs=epochs)
    else:
        fits, chosen = fit_all(X, Y, pairs, ANN_SEEDS + 100000 * draw + 1000 * s, None, False, MAX_EPOCHS, device, runner)
    return [(*fit, epochs) for fit, epochs in zip(fits, chosen)]


def ua_by_aa(X, Y, subsets, draws, n_held_out, runner):
    """PLSR-SVR's UA error per training size and draw, on held-out spectra with AA of 2 µM or less and of 10 µM or more."""
    low, high = Y[:, 2] <= 2, Y[:, 2] >= 10
    curve = {}
    for size in SIZES:
        runs = []
        for draw in range(draws):
            pairs = [subsets[draw, size, j] for j in range(n_held_out)]
            fits = runner(delayed(select_and_fit_job)(X, Y, tr, ts, None, False) for tr, ts in pairs)
            P = pooled_predictions(Y, pairs, [fit[1] for fit in fits])
            runs.append([score(Y[low], P[low])[1], score(Y[high], P[high])[1]])
        runs = np.asarray(runs)
        curve[size] = dict(aa_2_or_less=runs[:, 0].tolist(), aa_10_or_more=runs[:, 1].tolist())
        print(f"{size} compositions: UA at AA of 2 µM or less {runs[:, 0].mean():.1f}, at AA of 10 µM or more {runs[:, 1].mean():.1f}", flush=True)
    return curve


def save_curve(path, model, draws, runs):
    """Through a temporary file, because rewriting a file in place can leave stray bytes on a network share."""
    temporary = path + ".tmp"
    with open(temporary, "w") as f:
        json.dump(dict(model=model, compositions=SIZES, draws=draws, runs=runs), f, indent=2)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Error against the number of training compositions.")
    parser.add_argument("--model", required=True, choices=["PLSR-SVR", "ANN"], help="Model to fit")
    parser.add_argument("--ua-by-aa", action="store_true", help="Split PLSR-SVR's UA error by AA level instead")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--draws", type=int, default=DRAWS, help="Random orders of the training compositions")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    n_held_out = len(held_out_sets(Y))
    subsets = training_subsets(Y, args.draws)
    runner = Parallel(n_jobs=args.n_jobs)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if args.ua_by_aa:
        if args.model != "PLSR-SVR":
            parser.error("--ua-by-aa needs --model PLSR-SVR")
        path = os.path.join(OUTPUT_DIR, "PLSR-SVR UA by AA level.json")
        curve = ua_by_aa(X, Y, subsets, args.draws, n_held_out, runner)
        with open(path + ".tmp", "w") as f:
            json.dump(dict(draws=args.draws, rmse=curve), f, indent=2)
        os.replace(path + ".tmp", path)
        print("Saved to", path)
        return
    path = os.path.join(OUTPUT_DIR, f"{args.model}.json")
    runs = {}
    if os.path.exists(path):
        with open(path) as f:
            runs = json.load(f)["runs"]
    for draw in range(args.draws):
        for s, size in enumerate(SIZES):
            key = f"{draw}|{size}"
            if key in runs:
                continue
            start = time.time()
            if size == SIZES[-1] and f"0|{size}" in runs:
                runs[key] = runs[f"0|{size}"]
            else:
                pairs = [subsets[draw, size, j] for j in range(n_held_out)]
                fits = fit_point(args.model, X, Y, pairs, draw, s, args.device, runner)
                held_out = np.concatenate([ts for _, ts in pairs])
                runs[key] = dict(train_rmse=np.mean([score(Y[tr], fit[0]) for (tr, _), fit in zip(pairs, fits)], axis=0).tolist(), held_out_rmse=score(Y[held_out], np.vstack([fit[1] for fit in fits])).tolist(), mean_spectra=float(np.mean([len(tr) for tr, _ in pairs])), chosen=[fit[2] for fit in fits])
            save_curve(path, args.model, args.draws, runs)
            print(f"draw {draw}, {size} compositions: train {np.round(runs[key]['train_rmse'], 1)} held out {np.round(runs[key]['held_out_rmse'], 1)} median choice {int(np.median(runs[key]['chosen']))} max {max(runs[key]['chosen'])} | {(time.time() - start) / 60:.1f} min", flush=True)
    save_curve(path, args.model, args.draws, runs)
    print("Saved to", path)


if __name__ == "__main__":
    main()

# run_predictions.py
# Description: Rebuilds and saves the held-out predictions of PLSR-SVR, plain PLSR and ANN, whose result files keep only scores.
#              The Transformer reuses the epochs saved by run_ann.py with the same seeds, so only the final networks are refitted.
#              The printed scores must match the Test RMSE summaries of those two scripts. Predictions are saved unclipped.
# Usage: python run_predictions.py [--data PATH] [--n-jobs N] [--device DEVICE]

import argparse
import json
import os
import numpy as np
from joblib import Parallel, delayed

from peak_alignment import load_potentials
from run_ann import KFOLD_SEEDS, LOCO_SEEDS, MAX_EPOCHS, OUTPUT_DIR as ANN_DIR, fit_all
from run_plsr import select_and_fit_job as select_and_fit_plsr
from run_plsr_svr import select_and_fit_job
from shared import KFOLD, LOCO, group_kfold_sets, held_out_sets, load_spectra, pooled_predictions, score

OUTPUT_DIR = "./Output/Predictions"


def pool_each(Y, partitions, predictions):
    """One array of held-out predictions per partition."""
    pooled, start = [], 0
    for partition in partitions:
        pooled.append(pooled_predictions(Y, partition, predictions[start:start + len(partition)]))
        start += len(partition)
    return np.asarray(pooled)


def main():
    parser = argparse.ArgumentParser(description="Save the held-out predictions of PLSR-SVR, plain PLSR and ANN.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    potentials = load_potentials(args.data)
    runner = Parallel(n_jobs=args.n_jobs)
    saved = dict(Y=Y)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for align in [False, True]:
        with open(os.path.join(ANN_DIR, "alignment" if align else "", "results.json")) as f:
            chosen = json.load(f)
        for name, partitions, seed_base in [(KFOLD, [group_kfold_sets(Y, seed) for seed in range(10)], KFOLD_SEEDS), (LOCO, [held_out_sets(Y)], LOCO_SEEDS)]:
            flat = [pair for partition in partitions for pair in partition]
            ann, _ = fit_all(X, Y, flat, seed_base, potentials, align, MAX_EPOCHS, args.device, runner, epochs=chosen[name]["chosen_epochs"])
            plsr = runner(delayed(select_and_fit_job)(X, Y, tr, ts, potentials, align) for tr, ts in flat)
            key = f"{'alignment' if align else 'none'}|{name}"
            saved[f"ANN|{key}"] = pool_each(Y, partitions, [fit[1] for fit in ann])
            saved[f"PLSR-SVR|{key}"] = pool_each(Y, partitions, [fit[1] for fit in plsr])
            if not align:
                plain_plsr = runner(delayed(select_and_fit_plsr)(X, Y, tr, ts) for tr, ts in flat)
                saved[f"PLSR|{key}"] = pool_each(Y, partitions, [fit[1] for fit in plain_plsr])
            plain = np.round(np.mean([score(Y, p) for p in saved[f"PLSR|{key}"]], axis=0), 2) if not align else "not run"
            print(key, "ANN", np.round(np.mean([score(Y, p) for p in saved[f"ANN|{key}"]], axis=0), 2), "PLSR-SVR", np.round(np.mean([score(Y, p) for p in saved[f"PLSR-SVR|{key}"]], axis=0), 2), "PLSR", plain, flush=True)
            np.savez(os.path.join(OUTPUT_DIR, "held_out_predictions.npz"), **saved)
    print("Saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()

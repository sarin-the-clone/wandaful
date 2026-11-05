# run_ann.py
# Description: The Transformer, the comparison model, on the 148 spectra at fixed capacity, with no hyperparameter search.
#              For each test part: 5 networks on inner folds give the held-out error per epoch, the epoch with the lowest mean error
#              is kept, and those networks are discarded. One final network then trains on all the training spectra for that many
#              epochs and makes the predictions. The test part is never used to choose the epoch.
#              Test schemes: repeated 5-fold (main result) and leave-one-composition-out, on the same parts as run_plsr_svr.py.
#              With --align, peak alignment is fitted inside every training part and written to its own folder.
# Usage: python run_ann.py [--align] [--schemes 5-fold loco] [--repeats N] [--max-epochs N] [--data PATH] [--n-jobs N] [--device DEVICE]

import argparse
import json
import os
import numpy as np
import torch
from joblib import Parallel, delayed
from skorch.callbacks import GradientNormClipping, LRScheduler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau

from modeling import CVFoldScorer, NthDerivative, SafeStandardScaler, make_pipeline, make_skorch_net
from peak_alignment import load_potentials
from shared import KFOLD, LOCO, alignment_steps, group_kfold_sets, held_out_sets, inner_folds, load_spectra, pooled_predictions, score, write_results

OUTPUT_DIR = "./Output/ANN"
KFOLD_SEEDS = 7000000
LOCO_SEEDS = 8000000
MAX_EPOCHS = 150
# The capacity given to the network, from the search behind the first draft.
CAPACITY = {
    "reg__regressor__lr": 0.001,
    "reg__regressor__module__d_model": 32,
    "reg__regressor__module__dim_feedforward": 64,
    "reg__regressor__module__dropout": 0.1,
    "reg__regressor__module__nhead": 16,
    "reg__regressor__module__num_layers": 3,
    "reg__regressor__batch_size": 16,
    "xderiv__n": 1,
}


def make_network(X, Y, seed, device):
    """Seeded Transformer at fixed capacity, on one thread because the result also depends on the thread count."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_skorch_net(input_len=X.shape[1], n_targets=Y.shape[1], device=device)
    pipe = make_pipeline(X.shape[1], Y.shape[1], net=net, x_deriv_n=CAPACITY["xderiv__n"])
    pipe.set_params(**CAPACITY, reg__regressor__verbose=0)
    return pipe


def training_callbacks():
    """No early stopping, and the learning rate follows the training loss because the final network has no validation set."""
    return [GradientNormClipping(1.0), LRScheduler(policy=ReduceLROnPlateau, monitor="train_loss", mode="min", factor=0.5, patience=10, min_lr=1e-5)]


def fold_job(X, Y, fold_tr, fold_va, seed, max_epochs, potentials, align, device):
    """Held-out RMSE per epoch for one inner fold; preprocessing is fitted on the fold's training part only."""
    pipe = make_network(X, Y, seed, device)
    preprocess = Pipeline(alignment_steps(potentials, align) + [("xderiv", NthDerivative(n=1)), ("xscale", StandardScaler())]).fit(X[fold_tr], Y[fold_tr])
    scaler = SafeStandardScaler().fit(Y[fold_tr])
    scorer = CVFoldScorer(X_val_pre=preprocess.transform(X[fold_va]), y_val=Y[fold_va], y_transformer=scaler, every_k=1)
    net = pipe.named_steps["reg"].regressor
    net.set_params(callbacks=training_callbacks() + [scorer], train_split=None, max_epochs=max_epochs)
    net.fit(preprocess.transform(X[fold_tr]), scaler.transform(Y[fold_tr]))
    return np.asarray(net.history[:, "cv_rmse"], dtype=float)


def final_job(X, Y, tr, ts, epochs, seed, potentials, align, device):
    """One network on all the training spectra, for the number of epochs chosen by the inner folds; returns training and test predictions."""
    pipe = make_network(X, Y, seed, device)
    pipe.set_params(reg__regressor__callbacks=training_callbacks(), reg__regressor__train_split=None, reg__regressor__max_epochs=int(epochs))
    model = Pipeline(alignment_steps(potentials, align) + pipe.steps).fit(X[tr], Y[tr])
    return model.predict(X[tr]), model.predict(X[ts])


def fit_all(X, Y, pairs, seed_base, potentials, align, max_epochs, device, runner, epochs=None):
    """Fit the final network of every (training, test) pair, choosing its epochs on inner folds unless they are given; returns the fits and the epochs."""
    if epochs is None:
        jobs, owners = [], []
        for j, (tr, _) in enumerate(pairs):
            for k, (fold_tr, fold_va) in enumerate(inner_folds(Y[tr])):
                owners.append(j)
                jobs.append(delayed(fold_job)(X, Y, tr[fold_tr], tr[fold_va], seed_base + 10 * j + k, max_epochs, potentials, align, device))
        curves = runner(jobs)
        epochs = [int(np.argmin(np.mean([curve for owner, curve in zip(owners, curves) if owner == j], axis=0))) + 1 for j in range(len(pairs))]
    fits = runner(delayed(final_job)(X, Y, tr, ts, epochs[j], seed_base + 10 * j + 9, potentials, align, device) for j, (tr, ts) in enumerate(pairs))
    return fits, epochs


def main():
    parser = argparse.ArgumentParser(description="Transformer with epochs chosen by inner cross-validation.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--align", action="store_true", help="Apply peak alignment before the first derivative")
    parser.add_argument("--schemes", nargs="+", choices=["5-fold", "loco"], default=["5-fold", "loco"], help="Test schemes to run")
    parser.add_argument("--repeats", type=int, default=10, help="Random fold assignments for the 5-fold test scheme")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="Longest training tried in the inner folds")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    potentials = load_potentials(args.data)
    runner = Parallel(n_jobs=args.n_jobs)
    output_dir = os.path.join(OUTPUT_DIR, "alignment") if args.align else OUTPUT_DIR
    # Keep the results of a scheme that is not rerun.
    results = {}
    if os.path.exists(os.path.join(output_dir, "results.json")):
        with open(os.path.join(output_dir, "results.json")) as f:
            results = json.load(f)
    schemes = []
    if "5-fold" in args.schemes:
        schemes.append((KFOLD, [group_kfold_sets(Y, seed) for seed in range(args.repeats)], KFOLD_SEEDS))
    if "loco" in args.schemes:
        schemes.append((LOCO, [held_out_sets(Y)], LOCO_SEEDS))
    for name, partitions, seed_base in schemes:
        flat = [pair for partition in partitions for pair in partition]
        fits, epochs = fit_all(X, Y, flat, seed_base, potentials, args.align, args.max_epochs, args.device, runner)
        scores, start = [], 0
        for partition in partitions:
            scores.append(score(Y, pooled_predictions(Y, partition, [fit[1] for fit in fits[start:start + len(partition)]])))
            start += len(partition)
        scores = np.asarray(scores)
        print(f"{name} | epochs: median {int(np.median(epochs))}, range {min(epochs)}-{max(epochs)}, at the limit of {args.max_epochs} on {sum(e == args.max_epochs for e in epochs)}/{len(epochs)} | test RMSE {np.round(scores.mean(0), 2)} SD {np.round(scores.std(0), 2)}")
        results[name] = dict(chosen_epochs=epochs, per_partition=scores.tolist(), max_epochs=args.max_epochs)
        write_results(output_dir, results)
    print("Saved to", output_dir)


if __name__ == "__main__":
    main()

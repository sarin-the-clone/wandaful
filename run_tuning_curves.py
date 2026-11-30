# run_tuning_curves.py
# Description: Training and cross-validated error against the number of PLS components for PLSR-SVR and PLSR, and against epochs for the ANN.
#              Uses the 10 fold assignments of the 5-fold scheme on the
#              148 spectra, without alignment, with predictions clipped to 0-100 µM. These curves show how the error changes with each
#              setting; the reported scores come from the separate nested validation runs.
# Usage: python run_tuning_curves.py [--model {PLSR-SVR,ANN,PLSR}] [--repeats N] [--data PATH] [--n-jobs N] [--device DEVICE]

import argparse
import os
from functools import partial
import numpy as np
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_plsr import COMPONENTS as PLSR_COMPONENTS, make_model as make_plsr
from shared import group_kfold_sets, load_spectra, score

OUTPUT_DIR = "./Output/Tuning curves"
MODELS = ["PLSR-SVR", "ANN", "PLSR"]
ANN_SEEDS = 9700000


def component_job(X, Y, tr, ts, components, make_model):
    """Training and held-out RMSE per compound for every number of components."""
    train, held_out = [], []
    for n in components:
        model = make_model(n).fit(X[tr], Y[tr])
        train.append(score(Y[tr], model.predict(X[tr])))
        held_out.append(score(Y[ts], model.predict(X[ts])))
    return np.array(train), np.array(held_out)


def ann_job(X, Y, tr, ts, seed, device):
    """Training and held-out RMSE per compound for every epoch, as settings by compounds; preprocessing is fitted on the training part only."""
    from skorch.callbacks import Callback

    from modeling import NthDerivative, SafeStandardScaler
    from run_ann import MAX_EPOCHS, make_network, training_callbacks

    class ErrorPerEpoch(Callback):
        def __init__(self):
            self.train_ = []
            self.held_out_ = []

        def on_epoch_end(self, net, **kwargs):
            self.train_.append(score(Y[tr], scaler.inverse_transform(net.predict(X_train))))
            self.held_out_.append(score(Y[ts], scaler.inverse_transform(net.predict(X_held_out))))

    pipe = make_network(X, Y, seed, device)
    preprocess = Pipeline([("xderiv", NthDerivative(n=1)), ("xscale", StandardScaler())]).fit(X[tr])
    scaler = SafeStandardScaler().fit(Y[tr])
    X_train = preprocess.transform(X[tr])
    X_held_out = preprocess.transform(X[ts])
    tracker = ErrorPerEpoch()
    net = pipe.named_steps["reg"].regressor
    net.set_params(callbacks=training_callbacks() + [tracker], train_split=None, max_epochs=MAX_EPOCHS)
    net.fit(X_train, scaler.transform(Y[tr]))
    return np.array(tracker.train_), np.array(tracker.held_out_)


def main():
    parser = argparse.ArgumentParser(description="Error against the number of PLS components and against epochs.")
    parser.add_argument("--model", choices=MODELS, help="Model to fit; all if left out")
    parser.add_argument("--repeats", type=int, default=10, help="Random fold assignments")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    partitions = [group_kfold_sets(Y, seed) for seed in range(args.repeats)]
    folds = [fold for partition in partitions for fold in partition]
    runner = Parallel(n_jobs=args.n_jobs)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for model in [args.model] if args.model else MODELS:
        if model == "ANN":
            from run_ann import MAX_EPOCHS

            x = np.arange(1, MAX_EPOCHS + 1)
            fits = runner(delayed(ann_job)(X, Y, tr, ts, ANN_SEEDS + 10 * j, args.device) for j, (tr, ts) in enumerate(folds))
        else:
            if model == "PLSR-SVR":
                from run_plsr_svr import COMPONENTS, make_model

                x = np.array(COMPONENTS)
                factory = partial(make_model, potentials=None, align=False)
            else:
                x = np.array(PLSR_COMPONENTS)
                factory = make_plsr
            fits = runner(delayed(component_job)(X, Y, tr, ts, x, factory) for tr, ts in folds)
        train, held_out = np.array([fit[0] for fit in fits]), np.array([fit[1] for fit in fits])
        path = os.path.join(OUTPUT_DIR, f"{model}.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, x=x, train=train, held_out=held_out)
        os.replace(path + ".tmp", path)
        best = int(np.argmin(held_out.mean(2).mean(0)))
        print(f"{model}: lowest mean CV RMSE at {x[best]} | CV {np.round(held_out.mean(0)[best], 1)} | training {np.round(train.mean(0)[best], 1)} | saved to {path}", flush=True)


if __name__ == "__main__":
    main()

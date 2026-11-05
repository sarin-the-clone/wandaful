# run_tuning_curves.py
# Description: Training and cross-validated error against the number of PLS components for PLSR-SVR and against epochs for the ANN,
#              the two settings chosen by the inner folds of the main results. Uses the 10 fold assignments of the 5-fold scheme on the
#              148 spectra, without alignment, with predictions clipped to 0-100 µM. These curves show how the error changes with each
#              setting; the reported scores come from run_plsr_svr.py and run_ann.py.
# Usage: python run_tuning_curves.py [--model {PLSR-SVR,ANN}] [--repeats N] [--data PATH] [--n-jobs N] [--device DEVICE]

import argparse
import os
import numpy as np
from joblib import Parallel, delayed
from skorch.callbacks import Callback
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modeling import NthDerivative, SafeStandardScaler
from run_ann import MAX_EPOCHS, make_network, training_callbacks
from run_plsr_svr import COMPONENTS, make_model
from shared import group_kfold_sets, load_spectra, score

OUTPUT_DIR = "./Output/Tuning curves"
MODELS = ["PLSR-SVR", "ANN"]
ANN_SEEDS = 9700000


class ErrorPerEpoch(Callback):
    """Training and held-out RMSE per compound after every epoch, in µM."""
    def __init__(self, X_train, Y_train, X_held_out, Y_held_out, y_scaler):
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_held_out = X_held_out
        self.Y_held_out = Y_held_out
        self.y_scaler = y_scaler
        self.train_ = []
        self.held_out_ = []
    def on_epoch_end(self, net, **kwargs):
        self.train_.append(score(self.Y_train, self.y_scaler.inverse_transform(net.predict(self.X_train))))
        self.held_out_.append(score(self.Y_held_out, self.y_scaler.inverse_transform(net.predict(self.X_held_out))))


def plsr_job(X, Y, tr, ts):
    """Training and held-out RMSE per compound for every number of components, as settings by compounds."""
    train, held_out = [], []
    for n in COMPONENTS:
        model = make_model(n, None, False).fit(X[tr], Y[tr])
        train.append(score(Y[tr], model.predict(X[tr])))
        held_out.append(score(Y[ts], model.predict(X[ts])))
    return np.array(train), np.array(held_out)


def ann_job(X, Y, tr, ts, seed, device):
    """Training and held-out RMSE per compound for every epoch, as settings by compounds; preprocessing is fitted on the training part only."""
    pipe = make_network(X, Y, seed, device)
    preprocess = Pipeline([("xderiv", NthDerivative(n=1)), ("xscale", StandardScaler())]).fit(X[tr])
    scaler = SafeStandardScaler().fit(Y[tr])
    X_train = preprocess.transform(X[tr])
    tracker = ErrorPerEpoch(X_train, Y[tr], preprocess.transform(X[ts]), Y[ts], scaler)
    net = pipe.named_steps["reg"].regressor
    net.set_params(callbacks=training_callbacks() + [tracker], train_split=None, max_epochs=MAX_EPOCHS)
    net.fit(X_train, scaler.transform(Y[tr]))
    return np.array(tracker.train_), np.array(tracker.held_out_)


def main():
    parser = argparse.ArgumentParser(description="Error against the number of PLS components and against epochs.")
    parser.add_argument("--model", choices=MODELS, help="Model to fit; both if left out")
    parser.add_argument("--repeats", type=int, default=10, help="Random fold assignments")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel fits")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    #
    X, Y, _ = load_spectra(args.data)
    folds = [pair for seed in range(args.repeats) for pair in group_kfold_sets(Y, seed)]
    runner = Parallel(n_jobs=args.n_jobs)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for model in [args.model] if args.model else MODELS:
        if model == "PLSR-SVR":
            x = np.array(list(COMPONENTS))
            fits = runner(delayed(plsr_job)(X, Y, tr, ts) for tr, ts in folds)
        else:
            x = np.arange(1, MAX_EPOCHS + 1)
            fits = runner(delayed(ann_job)(X, Y, tr, ts, ANN_SEEDS + 10 * j, args.device) for j, (tr, ts) in enumerate(folds))
        train, held_out = np.array([fit[0] for fit in fits]), np.array([fit[1] for fit in fits])
        path = os.path.join(OUTPUT_DIR, f"{model}.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, x=x, train=train, held_out=held_out)
        os.replace(path + ".tmp", path)
        best = int(np.argmin(held_out.mean(2).mean(0)))
        print(f"{model}: lowest mean CV RMSE at {x[best]} | CV {np.round(held_out.mean(0)[best], 1)} | training {np.round(train.mean(0)[best], 1)} | saved to {path}", flush=True)


if __name__ == "__main__":
    main()

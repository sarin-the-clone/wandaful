# run_wanda.py
# Author: Sarin Nhek
# Date : 20-08-2025
# Version 1.0
# Description: Main runner for dataset training using modeling.py.
#              Supports hyperparameter search or direct refit with known best parameters.

import os
import argparse
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch

from modeling import (
    search_then_refit,
    refit_with_known_params,
    plot_learning_curves,
    plot_all_param_pairs,
    evaluate_pipeline
)

# Default parameter grid
DEFAULT_PARAM_GRID = {
    "xderiv__n": [1],
    "reg__regressor__module__d_model": [16, 32],
    "reg__regressor__module__nhead": [2, 4],
    "reg__regressor__module__num_layers": [2, 3, 4],
    "reg__regressor__module__dim_feedforward": [32, 64, 128],
    "reg__regressor__module__dropout": [0.1, 0.2, 0.3],
    "reg__regressor__lr": [5e-4, 1e-3],
    "reg__regressor__batch_size": [8, 16, 32],
}

# Default best parameters (from prior search)
DEFAULT_BEST_PARAMS = {
    'reg__regressor__lr': 0.001,
    'reg__regressor__module__d_model': 32,
    'reg__regressor__module__dim_feedforward': 64,
    'reg__regressor__module__dropout': 0.1,
    'reg__regressor__module__nhead': 2,
    'reg__regressor__module__num_layers': 3,
    'reg__regressor__batch_size': 8,
    'xderiv__n': 1,
}

def load_matlab_dataset_raw(path="./DatasetWanda.mat"):
    """Load X,Y from MATLAB file; apply optional filtering but do NOT split into train/test.
    Returns
    -------
    X : (N, L) float32
    Y : (N, 3) float32
    """
    data = loadmat(path)
    # 
    Xtr = np.array(data["Xtr"][0, 0]["data"])[:, 5:]
    Ytr = np.array(data["Ytr"])
    Xts = np.array(data["Xts"][0, 0]["data"])[:, 5:]
    Yts = np.array(data["Yts"])
    # 
    X = np.vstack((Xtr, Xts))
    Y = np.vstack((Ytr, Yts))
    # 
    # Filter out High Y1 
    if True:
        mask = Y[:, 1] < 95
        X = X[mask]
        Y = Y[mask]
    # 
    # Filter out concentration 50 for Y1 and Y2
    if False:
        mask = (Y[:, 1] != 50) | (Y[:, 2] != 50)
        X = X[mask]
        Y = Y[mask]
    # 
    return X.astype("float32"), Y.astype("float32")

def split_data(X, Y, test_size=0.3, random_state=10, stratify=True, bins=(-np.inf, 40, 80, np.inf)):
    """Train/test split; if stratify=True, bin each Y column and combine into a single label."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    # 
    labels = None
    if stratify:
        edges = np.array(bins, dtype=np.float32)
        Y_binned = np.digitize(Y, edges) - 1
        # 
        # 3 targets assumed; if you may change this, generalize the base multipliers
        if Y_binned.shape[1] != 3:
            raise ValueError("split_data(stratify=True) expects Y to have 3 columns.")
        # 
        labels = Y_binned[:, 0] * 16 + Y_binned[:, 1] * 4 + Y_binned[:, 2]
    # 
    Xtr, Xts, Ytr, Yts = train_test_split(X, Y, test_size=test_size, stratify=labels, random_state=random_state)
    return Xtr, Ytr, Xts, Yts

def print_used_hparams(pipe):
    """Pretty-print the hyperparameters of the fitted pipeline/net."""
    try:
        reg = pipe.named_steps["reg"]
        net = reg.regressor_
    except Exception as e:
        print(f"[WARN] Could not access skorch net: {e}")
        return
    # 
    p = net.get_params()
    used = {
        "module__d_model": p.get("module__d_model"),
        "module__nhead": p.get("module__nhead"),
        "module__num_layers": p.get("module__num_layers"),
        "module__dim_feedforward": p.get("module__dim_feedforward"),
        "module__dropout": p.get("module__dropout"),
        "module__conv_stem": p.get("module__conv_stem"),
        "lr": p.get("lr"),
        "batch_size": p.get("batch_size"),
        "max_epochs": p.get("max_epochs"),
        "train_split": str(p.get("train_split")),
        "device": p.get("device"),
    }
    # 
    print("=== Used hyperparameters ===")
    for k, v in used.items():
        print(f"{k}: {v}")
    # 
    # pipeline-level bits
    try:
        xderiv_n = pipe.named_steps["xderiv"].n
        print(f"xderiv__n: {xderiv_n}")
    except Exception:
        pass


def plot_residuals_grid(Y_true, Y_pred, title_prefix="Residuals", save_filename=None):
    """For each target: left True vs Pred, right residual boxplot per unique True."""
    import numpy as np
    import matplotlib.pyplot as plt
    # 
    Y_cols = Y_true.shape[1]
    fig, axes = plt.subplots(Y_cols, 2, figsize=(12, 4 * Y_cols))
    if Y_cols == 1:
        axes = np.array([axes])
    # 
    for k in range(Y_cols):
        residuals = Y_true[:, k] - Y_pred[:, k]
        unique_vals = np.unique(Y_true[:, k])
        grouped = [residuals[Y_true[:, k] == val] for val in unique_vals]
        # 
        ax_scatter = axes[k, 0]
        ax_scatter.scatter(Y_true[:, k], Y_pred[:, k], alpha=0.5, label=f'Y{k+1}')
        ax_scatter.plot([Y_true[:, k].min(), Y_true[:, k].max()], [Y_true[:, k].min(), Y_true[:, k].max()], color='gray', linestyle='--', linewidth=1)
        ax_scatter.set_xlabel(f'True Y{k+1}')
        ax_scatter.set_ylabel(f'Predicted Y{k+1}')
        ax_scatter.set_title(f'{title_prefix}: True vs Pred (Y{k+1})')
        ax_scatter.grid(True, alpha=0.3)
        # 
        ax_box = axes[k, 1]
        ax_box.boxplot(grouped, positions=np.arange(len(unique_vals)), patch_artist=True)
        ax_box.axhline(0, color='k', linestyle='--', linewidth=1)
        ax_box.set_xticks(np.arange(len(unique_vals)))
        ax_box.set_xticklabels([str(int(v)) for v in unique_vals], rotation=45)
        ax_box.set_xlabel(f'True Y{k+1}')
        ax_box.set_ylabel('Residual (True - Pred)')
        ax_box.set_title(f'{title_prefix}: Residuals (Y{k+1}), σ={np.std(residuals):0.2f}')
        ax_box.grid(True, alpha=0.3)
    # 
    plt.tight_layout()
    if save_filename:
        plt.savefig(save_filename, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description="Run Wanda dataset regression pipeline.")
    parser.add_argument("--search", action="store_true", help="Run hyperparameter search instead of refit.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"), help="Device to run on: cpu or cuda")
    parser.add_argument("--no-stratify", action="store_false", dest="stratify", help="Disable stratified split (default: stratified).")
    parser.set_defaults(stratify=True)
    args = parser.parse_args()
    # 
    output_dir = "./Output/"
    os.makedirs(output_dir, exist_ok=True)
    # 
    X, Y = load_matlab_dataset_raw(args.data)
    # 
    Xtr, Ytr, Xts, Yts = split_data(X, Y, test_size=0.3, random_state=10, stratify=args.stratify, bins=(-np.inf, 40, 80, np.inf))
    input_len, n_targets = Xtr.shape[1], Ytr.shape[1]
    # 
    if args.search:
        print(">>> Running hyperparameter search ...")
        best_pipe, stats = search_then_refit(Xtr, Ytr, Xts, Yts, input_len=input_len, n_targets=n_targets, param_dist=DEFAULT_PARAM_GRID, device=args.device)
        print("Search complete. Stats:", stats)
        plot_learning_curves(best_pipe)
    else:
        print(">>> Refit with known best parameters ...")
        best_pipe, stats = refit_with_known_params(Xtr, Ytr, Xts, Yts, input_len=input_len, n_targets=n_targets, best_params=DEFAULT_BEST_PARAMS, device=args.device)
        print("Refit complete. Stats:", stats)
    # 
    print_used_hparams(best_pipe)
    rmse_tr, rmse_ts, Ytr_pred, Yts_pred = evaluate_pipeline(best_pipe, Xtr, Ytr, Xts, Yts, clip_to=(0.0, 100.0))
    print("Train RMSE per target:", rmse_tr)
    print("Test RMSE per target:", rmse_ts)
    # 
    plot_learning_curves(best_pipe, save_filename=output_dir+"Cross validation RMSEP curves"+".jpg" )
    plot_residuals_grid(Ytr, Ytr_pred, title_prefix="Train", save_filename=output_dir+"Prediction and Residuals for trainning set"+".jpg" )
    plot_residuals_grid(Yts, Yts_pred, title_prefix="Test", save_filename=output_dir+"Prediction and Residuals for test set "+".jpg" )


if __name__ == "__main__":
    main()



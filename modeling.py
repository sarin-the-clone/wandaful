# modeling.py
# Author: Sarin Nhek
# Date: 20-08-2025
# Version: 1.3
# Description: Spectral regression pipeline with Transformer (skorch + scikit-learn),
#              hyperparameter search (HalvingRandomSearchCV), and refit path with known params.

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau
from skorch import NeuralNetRegressor
from skorch.callbacks import EarlyStopping, GradientNormClipping, LRScheduler
from skorch.dataset import ValidSplit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV
from itertools import combinations
from matplotlib.colors import Normalize
from matplotlib.cm import get_cmap, ScalarMappable

# ------------------------- Device selection -------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ------------------------- Utilities -------------------------

def rmse(true, pred, axis=0):
    """
    Compute RMSE along given axis.
    """
    true = np.asarray(true, dtype=np.float32); pred = np.asarray(pred, dtype=np.float32)
    return np.sqrt(np.mean((true - pred) ** 2, axis=axis))

# ------------------------- Preprocessing -------------------------

class NthDerivative(BaseEstimator, TransformerMixin):
    """
    Discrete n-th derivative along axis=1, length-preserving via prepend.
    """
    def __init__(self, n=1, axis=1):
        self.n = n; self.axis = axis
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        Xd = np.asarray(X, dtype=np.float32)
        for _ in range(self.n):
            first = np.take(Xd, [0], axis=self.axis)
            Xd = np.diff(Xd, axis=self.axis, prepend=first)
        return Xd.astype(np.float32)

class SafeStandardScaler(BaseEstimator, TransformerMixin):
    """
    Scaler for targets that avoids division by very small std.
    """
    def fit(self, Y, *_):
        Y = np.asarray(Y, dtype=np.float32); self.mean_ = Y.mean(axis=0).astype(np.float32); self.scale_ = Y.std(axis=0, ddof=0).astype(np.float32); self.scale_[self.scale_ < 1e-12] = np.float32(1.0); return self
    def transform(self, Y):
        Y = np.asarray(Y, dtype=np.float32); return ((Y - self.mean_) / self.scale_).astype(np.float32)
    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=np.float32); return (Z * self.scale_ + self.mean_).astype(np.float32)

# ------------------------- Transformer model -------------------------

class PositionalEncoding(nn.Module):
    """
    Standard sine-cosine positional encoding.
    """
    def __init__(self, d_model, max_len=10000, dropout=0.1):
        super().__init__(); self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model); pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1); div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]; return self.dropout(x)

class AttnEncoderLayer(nn.TransformerEncoderLayer):
    """
    Encoder layer that stores per-head self-attention in .last_attn.
    """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('batch_first', True)
        super().__init__(*args, **kwargs)
        self.last_attn = None
    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal: bool = False):
        out, attn = self.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=False, is_causal=is_causal)
        self.last_attn = attn.detach(); return self.dropout1(out)

class SpectraTransformer(nn.Module):
    """
    1D Transformer for spectra regression with attention capture. Inputs are (B, L).
    """
    def __init__(self, 
                input_len, 
                n_targets, 
                d_model=128, 
                nhead=4, 
                num_layers=3, 
                dim_feedforward=256, 
                dropout=0.1, 
                conv_stem=False, 
                stem_channels=32, 
                stem_kernel=7, 
                stem_stride=2):
        super().__init__(); self.conv_stem = conv_stem
        if conv_stem:
            self.stem = nn.Sequential(nn.Conv1d(1, stem_channels, kernel_size=stem_kernel, stride=stem_stride, padding=stem_kernel // 2), nn.ReLU(), nn.Conv1d(stem_channels, stem_channels, kernel_size=3, padding=1), nn.ReLU())
            self.stem_proj = nn.Linear(stem_channels, d_model); self.out_len = (input_len + stem_stride - 1) // stem_stride
        else:
            self.token_proj = nn.Linear(1, d_model); self.out_len = input_len
        self.posenc = PositionalEncoding(d_model, max_len=self.out_len, dropout=dropout)
        enc_layer = AttnEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, norm_first=True, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, n_targets))
    # 
    def forward(self, x):
        if self.conv_stem:
            z = x.unsqueeze(1); z = self.stem(z); z = z.transpose(1, 2); z = self.stem_proj(z)
        else:
            z = self.token_proj(x.unsqueeze(-1))
        z = self.posenc(z); z = self.encoder(z); z = z.mean(dim=1); return self.head(z)
    # 
    def get_attention_maps(self):
        maps = []
        for layer in self.encoder.layers: maps.append(getattr(layer, 'last_attn', None))
        return maps

# ------------------------- Pipeline builders -------------------------

def make_skorch_net(input_len, 
                    n_targets, 
                    d_model=128, 
                    nhead=4, 
                    num_layers=3, 
                    dim_feedforward=256, 
                    dropout=0.1, 
                    conv_stem=False, 
                    max_epochs=300, 
                    lr=1e-3, 
                    batch_size=64, 
                    valid_frac=0.1, 
                    early_stop_patience=20, 
                    clip_grad_norm=1.0, 
                    sched_factor=0.5, 
                    sched_patience=10, 
                    sched_min_lr=1e-5, 
                    device=device):
    """
    Create a NeuralNetRegressor wrapping SpectraTransformer with ES, grad clip, ReduceLROnPlateau.
    """
    net = NeuralNetRegressor(SpectraTransformer, 
                            module__input_len=input_len, 
                            module__n_targets=n_targets, 
                            module__d_model=d_model, 
                            module__nhead=nhead, 
                            module__num_layers=num_layers, 
                            module__dim_feedforward=dim_feedforward, 
                            module__dropout=dropout, 
                            module__conv_stem=conv_stem, 
                            max_epochs=max_epochs, lr=lr, 
                            optimizer=optim.Adam, 
                            criterion=nn.MSELoss, 
                            batch_size=batch_size, 
                            train_split=ValidSplit(valid_frac, 
                                                random_state=42), 
                                                callbacks=[EarlyStopping(monitor='valid_loss', 
                                                                        patience=early_stop_patience, 
                                                                        load_best=True), 
                                                                        GradientNormClipping(clip_grad_norm), 
                                                                        LRScheduler(policy=ReduceLROnPlateau, 
                                                                                    monitor='valid_loss', 
                                                                                    mode='min', 
                                                                                    factor=sched_factor, 
                                                                                    patience=sched_patience, 
                                                                                    min_lr=sched_min_lr
                                                                                    )
                                                        ], 
                            device=device)
    return net

def make_pipeline(input_len, 
                n_targets, 
                net=None, 
                x_deriv_n=1):
    """
    Build sklearn Pipeline: derivative → X-scaler → Y-scaler(TTR) → skorch net.
    """
    if net is None: 
        net = make_skorch_net(input_len, n_targets)
    reg = TransformedTargetRegressor(regressor=net, transformer=SafeStandardScaler(), check_inverse=False)
    pipe = Pipeline([("xderiv", NthDerivative(n=x_deriv_n)), ("xscale", StandardScaler()), ("reg", reg)])
    return pipe

# ------------------------- Hyperparameter search -------------------------
def halving_search(pipe, 
                Xtr, 
                Ytr, 
                param_dist, 
                min_resources=40, 
                max_resources=320, 
                factor=3, 
                cv_splits=10, 
                scoring="neg_mean_squared_error", 
                n_jobs=-1, 
                verbose=2, 
                random_state=42):
    """
    Run HalvingRandomSearchCV over the provided pipeline. Resource is reg__regressor__max_epochs.
    """
    pipe.set_params(reg__regressor__max_epochs=min_resources)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = HalvingRandomSearchCV(estimator=pipe, 
                                param_distributions=param_dist, 
                                resource="reg__regressor__max_epochs", 
                                min_resources=min_resources, 
                                max_resources=max_resources, 
                                factor=factor, 
                                random_state=random_state, 
                                scoring=scoring, 
                                cv=cv, 
                                n_jobs=n_jobs, 
                                verbose=verbose, 
                                refit=True)
    search.fit(Xtr.astype("float32"), Ytr.astype("float32")); return search

def best_from_search(search):
    """
    Extract best params and CV RMSEP from a fitted Halving/Random/Grid search.
    """
    res = search.cv_results_
    best_idx = int(np.argmin(res['rank_test_score']))
    best_params = res['params'][best_idx]
    best_rmsep = float(np.sqrt(-res['mean_test_score'][best_idx]))
    return best_params, best_rmsep

# ------------------------- Evaluation & plots -------------------------
def evaluate_pipeline(pipe, Xtr, Ytr, Xts, Yts, clip_to=(0.0, 100.0)):
    """
    Compute per-target RMSE on train/test and return preds; assumes pipe is already fit.
    """
    Ytr_pred = pipe.predict(Xtr.astype("float32")); Yts_pred = pipe.predict(Xts.astype("float32"))
    if clip_to is not None:
        lo, hi = clip_to; Ytr_pred = np.clip(Ytr_pred, lo, hi); Yts_pred = np.clip(Yts_pred, lo, hi)
    rmse_tr = rmse(Ytr, Ytr_pred, 0)
    rmse_ts = rmse(Yts, Yts_pred, 0)
    return rmse_tr, rmse_ts, Ytr_pred, Yts_pred

def _get_skorch_net(est):
    """
    Return fitted skorch net from a pipeline or net; else None.
    """
    if hasattr(est, 'history') and est.history is not None: return est
    if hasattr(est, 'named_steps') and 'reg' in est.named_steps:
        reg = est.named_steps['reg']
        if hasattr(reg, 'regressor_') and hasattr(reg.regressor_, 'history') and reg.regressor_.history is not None: return reg.regressor_
    return None

def plot_learning_curves(est, metric='valid_loss', save_filename=None):
    """
    Plot train/valid MSE and RMSE vs epoch from a fitted skorch net (or pipeline containing it).
    """
    net = _get_skorch_net(est)
    if net is None: print('No fitted skorch net found.'); return
    hist = net.history
    if len(hist) == 0: print('History is empty. Did training run?'); return
    # 
    epochs = list(range(1, len(hist) + 1))
    train_mse = np.array(hist[:, 'train_loss'], dtype=float)
    valid_mse = None
    if 'valid_loss' in hist[0] and hist[:, 'valid_loss'] is not None: valid_mse = np.array(hist[:, 'valid_loss'], dtype=float)
    # 
    plt.figure(figsize=(7, 5)); plt.plot(epochs, np.sqrt(train_mse), label='Train RMSE', marker='o', linewidth=1)
    if valid_mse is not None: plt.plot(epochs, np.sqrt(valid_mse), label='Valid RMSE', marker='s', linewidth=1)
    plt.xlabel('Epoch'); plt.ylabel('RMSE')
    plt.title('Learning Curves (RMSE)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_filename:
        plt.savefig(save_filename, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

# ------------------------- CV landscape plots -------------------------
def _rmsep_array(search):
    res = search.cv_results_; rmsep = np.sqrt(-np.array(res['mean_test_score'], dtype=float)); return res, rmsep

def _best_params_from_results(search):
    res = search.cv_results_; best_idx = int(np.argmax(res['mean_test_score'])); return res['params'][best_idx]

def all_varying_pairs(param_dist):
    varying = [k for k, v in param_dist.items() if isinstance(v, (list, tuple, set)) and len(v) > 1]; return list(combinations(varying, 2))

def plot_all_param_pairs(search, param_dist, aggregate="min", cmap_name="viridis", max_cols=3, figsize_scale=3.6, save_filename=None):
    """
    Plot RMSEP heatmaps for all varying hyperparameter pairs.
    """
    res, rmsep = _rmsep_array(search); best_params = _best_params_from_results(search); pairs = all_varying_pairs(param_dist)
    if not pairs: print("No varying hyperparameter pairs found."); return
    n = len(pairs); ncols = min(max_cols, n); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_scale * ncols, figsize_scale * nrows)); axes = np.atleast_1d(axes).ravel()
    for ax, (x_param, y_param) in zip(axes, pairs):
        bucket = {}
        for i, p in enumerate(res['params']):
            if (x_param in p) and (y_param in p):
                key = (p[x_param], p[y_param]); bucket.setdefault(key, []).append(float(rmsep[i]))
        if not bucket: ax.set_title(f"{x_param} × {y_param}\n(no data)"); ax.axis('off'); continue
        keyf = lambda v: (v if isinstance(v, (int, float)) else str(v))
        xs = sorted({k[0] for k in bucket}, key=keyf); ys = sorted({k[1] for k in bucket}, key=keyf)
        xi = {v: i for i, v in enumerate(xs)}; yi = {v: i for i, v in enumerate(ys)}
        grid = np.full((len(ys), len(xs)), np.nan, dtype=float)
        for (x, y), vals in bucket.items():
            val = min(vals) if aggregate == "min" else float(np.mean(vals)); grid[yi[y], xi[x]] = val
        vmin, vmax = np.nanmin(grid), np.nanmax(grid); norm = Normalize(vmin=vmin, vmax=vmax); cmap = get_cmap(cmap_name)
        try: cmap = cmap.with_extremes(bad='lightgray')
        except Exception: cmap.set_bad('lightgray')
        masked = np.ma.masked_invalid(grid); im = ax.imshow(masked, origin='lower', aspect='auto', cmap=cmap, norm=norm)
        ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=45, ha='right'); ax.set_yticks(range(len(ys))); ax.set_yticklabels(ys)
        ax.set_xlabel(x_param); ax.set_ylabel(y_param); ax.set_title(f"{x_param} × {y_param} ({aggregate})")
        if (x_param in best_params) and (y_param in best_params):
            bx, by = best_params[x_param], best_params[y_param]
            if (bx in xi) and (by in yi):
                ax.plot([xi[bx]], [yi[by]], marker='*', markersize=16, color='red', markeredgecolor='black'); ax.annotate("best", (xi[bx], yi[by]), textcoords="offset points", xytext=(6, 6), fontsize=9, color='red')
        m = ScalarMappable(norm=norm, cmap=cmap); m.set_array([]); fig.colorbar(m, ax=ax, shrink=0.75, pad=0.04, label="RMSEP (CV)")
    for j in range(len(pairs), len(axes)): axes[j].axis('off')
    plt.tight_layout();
    if save_filename:
        plt.savefig(save_filename, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# ------------------------- High-level workflows -------------------------
def search_then_refit(Xtr, Ytr, Xts, Yts, input_len, n_targets, param_dist, halving_cfg=None, device=device, clip_to=(0.0, 100.0)):
    """
    End-to-end: build pipeline → halving search → report train/test RMSE → return best pipeline.
    """
    net = make_skorch_net(input_len=input_len, n_targets=n_targets, device=device)
    pipe = make_pipeline(input_len, n_targets, net=net, x_deriv_n=1)
    if halving_cfg is None: 
        halving_cfg = dict(min_resources=40, max_resources=320, factor=3, cv_splits=10, scoring="neg_mean_squared_error", n_jobs=-1, verbose=2, random_state=42)
    # 
    search = halving_search(pipe, Xtr, Ytr, param_dist, **halving_cfg)
    best_params, best_rmsep = best_from_search(search)
    print("Best params:", best_params)
    print("Best CV RMSEP:", best_rmsep)
    # 
    best_pipe = search.best_estimator_
    rmse_tr, rmse_ts, Ytr_pred, Yts_pred = evaluate_pipeline(best_pipe, Xtr, Ytr, Xts, Yts, clip_to=clip_to)
    # 
    print("Train RMSE per target:", rmse_tr); print("Test RMSE per target:", rmse_ts)
    net_fit = best_pipe.named_steps["reg"].regressor_; n_epochs = len(net_fit.history); print("Refit epochs:", n_epochs)
    if 'valid_loss' in net_fit.history[0]: best_epoch = int(np.argmin(net_fit.history[:, 'valid_loss']) + 1); print("Best epoch (by valid_loss):", best_epoch)
    return best_pipe, dict(best_params=best_params, best_cv_rmsep=best_rmsep, train_rmse=rmse_tr, test_rmse=rmse_ts)

def refit_with_known_params(Xtr, Ytr, Xts, Yts, input_len, n_targets, best_params, device=device, clip_to=(0.0, 100.0)):
    """
    Refit the pipeline directly from known best hyperparameters.
    """
    net = make_skorch_net(input_len=input_len, n_targets=n_targets, device=device)
    pipe = make_pipeline(input_len, n_targets, net=net, x_deriv_n=best_params.get("xderiv__n", 1))
    pipe.set_params(**best_params); pipe.fit(Xtr.astype("float32"), Ytr.astype("float32"))
    rmse_tr, rmse_ts, Ytr_pred, Yts_pred = evaluate_pipeline(pipe, Xtr, Ytr, Xts, Yts, clip_to=clip_to)
    print("Train RMSE per target:", rmse_tr); print("Test RMSE per target:", rmse_ts)
    net_fit = pipe.named_steps["reg"].regressor_; n_epochs = len(net_fit.history); print("Refit epochs:", n_epochs)
    if 'valid_loss' in net_fit.history[0]: best_epoch = int(np.argmin(net_fit.history[:, 'valid_loss']) + 1); print("Best epoch (by valid_loss):", best_epoch)
    return pipe, dict(train_rmse=rmse_tr, test_rmse=rmse_ts)
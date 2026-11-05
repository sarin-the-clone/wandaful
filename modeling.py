# modeling.py
# Author: Sarin Nhek
# Date: 20-08-2025
# Version: 1.3
# Description: The Transformer for 1D spectra, its preprocessing and the per-fold scorer used to choose the number of epochs.

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from skorch import NeuralNetRegressor
from skorch.callbacks import Callback, EarlyStopping, GradientNormClipping, LRScheduler
from skorch.dataset import ValidSplit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

# ------------------------- Device selection -------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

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

class CVFoldScorer(Callback):
    def __init__(self, X_val_pre, y_val, y_transformer=None, name='cv_rmse', every_k=10):
        self.X_val_pre=np.asarray(X_val_pre,dtype=np.float32); self.y_val=np.asarray(y_val,dtype=np.float32); self.y_transformer=y_transformer; self.name=name; self.every_k=max(1,int(every_k))
    def on_epoch_end(self, net, **kwargs):
        epoch=len(net.history)
        if (epoch%self.every_k)!=0: net.history[-1][self.name]=net.history[-2].get(self.name,np.nan) if epoch>1 else np.nan; return
        y_pred=net.predict(self.X_val_pre).astype(np.float32)
        if self.y_transformer is not None: y_pred=self.y_transformer.inverse_transform(y_pred)
        err=np.sqrt(np.mean((self.y_val-y_pred)**2,axis=0))
        net.history[-1][self.name]=float(np.mean(err))

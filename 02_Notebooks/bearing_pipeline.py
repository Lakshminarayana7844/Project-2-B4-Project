"""Shared reproducible pipeline helpers for Project 2 (Bearing RUL).

Provides PEP-8 compliant utilities for:
- Official IEEE PHM 2012 asymmetric scoring
- Error breakdown as a function of remaining life (RUL bins)
- Multi-seed PyTorch 1D-CNN + LSTM sequence modeling
- Parameter sensitivity and naive baseline checks
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def phm2012_score(y_true_h: np.ndarray, y_pred_h: np.ndarray) -> float:
    """Compute official IEEE PHM 2012 asymmetric score (higher is better)."""
    y_true = np.asarray(y_true_h, dtype=float)
    y_pred = np.asarray(y_pred_h, dtype=float)
    er = np.where(y_true > 0, (y_true - y_pred) / y_true * 100.0, 0.0)
    a_vals = np.where(
        er <= 0.0,
        np.exp(-np.log(0.5) * (er / 5.0)),
        np.exp(np.log(0.5) * (er / 20.0)),
    )
    return float(np.mean(a_vals))


def compute_rul_bin_errors(
    df_eval: pd.DataFrame,
    true_col: str = "true_rul_h",
    pred_col: str = "pred_rul_h",
) -> pd.DataFrame:
    """Compute MAE and RMSE across remaining-life (RUL) bins."""
    bins = [(-1e9, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)]
    labels = ["0.0-0.5 h", "0.5-1.0 h", "1.0-2.0 h", "> 2.0 h"]
    rows = []
    for (lo, hi), lbl in zip(bins, labels):
        sub = df_eval[(df_eval[true_col] > lo) & (df_eval[true_col] <= hi)]
        if len(sub) == 0:
            continue
        yt = sub[true_col].to_numpy() * 60.0
        yp = sub[pred_col].to_numpy() * 60.0
        rows.append(
            {
                "rul_bin": lbl,
                "n_rows": int(len(sub)),
                "mae_min": round(float(mean_absolute_error(yt, yp)), 2),
                "rmse_min": round(float(root_mean_squared_error(yt, yp)), 2),
            }
        )
    return pd.DataFrame(rows)


def build_causal_sequences(
    df: pd.DataFrame,
    feat_cols: list[str],
    seq_len: int = 12,
    last_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal sliding windows (seq_len steps) per bearing."""
    xs, ys, groups = [], [], []
    for bid, g in df.groupby("bearing_id", sort=False):
        g_s = g.sort_values("step_idx")
        mat = g_s[feat_cols].to_numpy(dtype=np.float32)
        tgt = g_s["rul_h"].to_numpy(dtype=np.float32)
        n = len(g_s)
        indices = [n - 1] if last_only else list(range(n))
        for i in indices:
            start = i - seq_len + 1
            if start >= 0:
                win = mat[start : i + 1]
            else:
                pad = np.repeat(mat[0:1], -start, axis=0)
                win = np.vstack([pad, mat[0 : i + 1]])
            xs.append(win)
            ys.append(tgt[i])
            groups.append(bid)
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(groups),
    )


class ConvLSTMNet(nn.Module):
    """Lightweight causal 1D-CNN + LSTM regressor for RUL sequences."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(n_features, 24, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(24, 24, batch_first=True)
        self.head = nn.Linear(24, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(out[:, -1, :]).squeeze(-1)


def _fit_predict_cnn_lstm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    seed: int,
    epochs: int = 18,
) -> np.ndarray:
    """Train ConvLSTMNet deterministically for one seed and predict."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_tr, seq_len, n_feat = x_tr.shape
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr.reshape(-1, n_feat)).reshape(
        n_tr, seq_len, n_feat
    )
    x_te_s = scaler.transform(x_te.reshape(-1, n_feat)).reshape(
        len(x_te), seq_len, n_feat
    )
    model = ConvLSTMNet(n_feat)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    ds = TensorDataset(
        torch.tensor(x_tr_s, dtype=torch.float32),
        torch.tensor(np.minimum(y_tr, 2.0), dtype=torch.float32),
    )
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=256, shuffle=True, generator=gen)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(x_te_s, dtype=torch.float32)).numpy()
    return np.clip(preds, 0.0, 2.0)


def train_cnn_lstm_lobo_and_test(
    df_learn: pd.DataFrame,
    df_test: pd.DataFrame,
    feat_cols: list[str],
    seeds: tuple[int, ...] = (0, 7, 21, 42, 99),
    seq_len: int = 12,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run 5-seed LOBO + Test11 evaluation for the 1D-CNN + LSTM model."""
    x_all, y_all, g_all = build_causal_sequences(df_learn, feat_cols, seq_len)
    x_cut, y_cut, g_cut = build_causal_sequences(
        df_test, feat_cols, seq_len, last_only=True
    )
    logo = LeaveOneGroupOut()
    seed_rows = []
    for seed in seeds:
        oof = np.zeros(len(y_all), dtype=float)
        for tr_idx, va_idx in logo.split(x_all, y_all, g_all):
            oof[va_idx] = _fit_predict_cnn_lstm(
                x_all[tr_idx], y_all[tr_idx], x_all[va_idx], seed=seed
            )
        pred_cut = _fit_predict_cnn_lstm(x_all, y_all, x_cut, seed=seed)
        act_mask = y_all <= 2.0
        seed_rows.append(
            {
                "seed": seed,
                "lobo_active_mae_min": float(
                    mean_absolute_error(y_all[act_mask], oof[act_mask]) * 60.0
                ),
                "test11_mae_min": float(
                    mean_absolute_error(y_cut, pred_cut) * 60.0
                ),
                "test11_rmse_min": float(
                    root_mean_squared_error(y_cut, pred_cut) * 60.0
                ),
                "phm2012_score": phm2012_score(y_cut, pred_cut),
            }
        )
    df_seeds = pd.DataFrame(seed_rows)
    summary = {
        "lobo_active_mae_mean": round(
            float(df_seeds["lobo_active_mae_min"].mean()), 2
        ),
        "lobo_active_mae_std": round(
            float(df_seeds["lobo_active_mae_min"].std(ddof=1)), 2
        ),
        "test11_mae_mean": round(float(df_seeds["test11_mae_min"].mean()), 2),
        "test11_mae_std": round(
            float(df_seeds["test11_mae_min"].std(ddof=1)), 2
        ),
        "test11_rmse_mean": round(
            float(df_seeds["test11_rmse_min"].mean()), 2
        ),
        "phm_mean": round(float(df_seeds["phm2012_score"].mean()), 4),
        "phm_std": round(float(df_seeds["phm2012_score"].std(ddof=1)), 4),
    }
    return df_seeds, summary


def run_naive_baselines(
    df_learn: pd.DataFrame, df_test_cut: pd.DataFrame
) -> pd.DataFrame:
    """Evaluate simple naive and single-feature RMS linear baselines."""
    y_all = np.minimum(df_learn["rul_h"].to_numpy(), 2.0)
    g_all = df_learn["bearing_id"].to_numpy()
    x_rms = df_learn[["rms_mag_norm_roll30"]].to_numpy()
    y_cut = df_test_cut["rul_h"].to_numpy()
    x_cut_rms = df_test_cut[["rms_mag_norm_roll30"]].to_numpy()
    logo = LeaveOneGroupOut()
    oof_mean, oof_rms = np.zeros(len(y_all)), np.zeros(len(y_all))
    for tr_idx, va_idx in logo.split(x_rms, y_all, g_all):
        oof_mean[va_idx] = float(np.mean(y_all[tr_idx]))
        lr = LinearRegression().fit(x_rms[tr_idx], y_all[tr_idx])
        oof_rms[va_idx] = np.clip(lr.predict(x_rms[va_idx]), 0.0, 2.0)
    pred_cut_mean = np.full(len(y_cut), float(np.mean(y_all)))
    lr_full = LinearRegression().fit(x_rms, y_all)
    pred_cut_rms = np.clip(lr_full.predict(x_cut_rms), 0.0, 2.0)
    act = df_learn["rul_h"].to_numpy() <= 2.0
    rows = []
    for name, oof_p, cut_p in [
        ("Naive Mean RUL (Constant)", oof_mean, pred_cut_mean),
        ("Simple Linear RMS Regression", oof_rms, pred_cut_rms),
    ]:
        rows.append(
            {
                "model": name,
                "lobo_active_mae_min": round(
                    float(mean_absolute_error(y_all[act], oof_p[act]) * 60.0),
                    2,
                ),
                "test11_mae_min": round(
                    float(mean_absolute_error(y_cut, cut_p) * 60.0), 2
                ),
                "test11_rmse_min": round(
                    float(root_mean_squared_error(y_cut, cut_p) * 60.0), 2
                ),
                "phm2012_score": round(phm2012_score(y_cut, cut_p), 4),
            }
        )
    return pd.DataFrame(rows)

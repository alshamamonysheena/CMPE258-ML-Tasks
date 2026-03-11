#!/usr/bin/env python3
"""
Task: rnn_lvl5_timeseries_forecast
Series: Sequence Models (RNN/LSTM) — Level 5
Algorithm: LSTM Univariate Time Series Forecasting

Description:
    Implements an LSTM model to forecast a univariate time series
    generated from a noisy sine wave. This task introduces a new
    dataset type (time series) and a sequence-to-one forecasting
    objective not covered in the existing RNN series (which covers
    char-level generation, sentiment classification, seq2seq, and
    packed sequences).

Mathematical Formulation:
    Given a sliding window of T past observations x_{t-T+1}, ..., x_t,
    the model predicts the next value x_{t+1}.

    LSTM update equations:
        f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)   # forget gate
        i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)   # input gate
        o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)   # output gate
        c_t = f_t * c_{t-1} + i_t * tanh(W_c * [h_{t-1}, x_t] + b_c)
        h_t = o_t * tanh(c_t)

    Loss: MSE = (1/N) * sum((y_pred_i - y_true_i)^2)
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Required protocol functions
# ---------------------------------------------------------------------------

def get_task_metadata():
    """Return metadata about the task."""
    return {
        'task_id': 'rnn_lvl5_timeseries_forecast',
        'series': 'Sequence Models (RNN/LSTM)',
        'level': 5,
        'algorithm': 'LSTM Univariate Time Series Forecasting',
        'description': (
            'LSTM forecasting on a synthetic noisy sine-wave time series. '
            'Sliding-window sequence-to-one regression — new dataset type '
            'not covered in existing RNN tasks.'
        ),
        'loss_type': 'mse',
        'optimization': 'Adam',
    }


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    """Return CUDA device if available, otherwise CPU."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _generate_sine_series(n_points=1000, noise_std=0.05):
    """Generate a noisy sine wave time series."""
    t = np.linspace(0, 8 * np.pi, n_points)
    series = np.sin(t) + np.random.normal(0, noise_std, n_points)
    return series.astype(np.float32)


def _build_windows(series, window_size):
    """Convert a 1-D series into (X, y) sliding windows."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i: i + window_size])
        y.append(series[i + window_size])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def make_dataloaders(cfg=None):
    """
    Create train and validation DataLoaders from a synthetic sine-wave series.

    cfg keys (all optional):
        n_points    (int)   total time steps          default 1000
        window_size (int)   look-back window          default 30
        train_ratio (float) fraction for training     default 0.80
        batch_size  (int)   mini-batch size           default 32
        noise_std   (float) noise on the sine wave    default 0.05

    Returns:
        train_loader, val_loader
    """
    cfg = cfg or {}
    n_points    = cfg.get('n_points',    1000)
    window_size = cfg.get('window_size', 30)
    train_ratio = cfg.get('train_ratio', 0.80)
    batch_size  = cfg.get('batch_size',  32)
    noise_std   = cfg.get('noise_std',   0.05)

    series = _generate_sine_series(n_points, noise_std)

    X, y = _build_windows(series, window_size)

    n_train = int(len(X) * train_ratio)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]

    # shape: (N, window_size, 1) — LSTM expects (batch, seq, features)
    X_train_t = torch.tensor(X_train).unsqueeze(-1)
    y_train_t = torch.tensor(y_train).unsqueeze(-1)
    X_val_t   = torch.tensor(X_val).unsqueeze(-1)
    y_val_t   = torch.tensor(y_val).unsqueeze(-1)

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t,   y_val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """Single-feature univariate LSTM forecaster."""

    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last    = out[:, -1, :]        # take last time step
        return self.fc(last)           # (batch, 1)


def build_model(cfg=None):
    """Build and return the LSTMForecaster."""
    cfg = cfg or {}
    model = LSTMForecaster(
        input_size=1,
        hidden_size=cfg.get('hidden_size', 64),
        num_layers=cfg.get('num_layers',   2),
        dropout=cfg.get('dropout',         0.2),
    )
    device = get_device()
    return model.to(device)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, loaders, cfg=None):
    """
    Train the LSTMForecaster.

    Returns:
        dict with keys: loss_history, val_loss_history
    """
    cfg = cfg or {}
    epochs = cfg.get('epochs', 30)
    lr     = cfg.get('lr',     1e-3)

    train_loader, val_loader = loaders
    device    = get_device()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history     = []
    val_loss_history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss   = criterion(y_pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches
        loss_history.append(avg_loss)

        val_metrics = evaluate(model, val_loader, cfg)
        val_loss_history.append(val_metrics['mse'])

        if (epoch + 1) % 5 == 0:
            print(
                f'Epoch [{epoch+1:3d}/{epochs}]  '
                f'Train MSE: {avg_loss:.6f}  '
                f'Val MSE: {val_metrics["mse"]:.6f}  '
                f'Val R2: {val_metrics["r2"]:.4f}'
            )

    return {'loss_history': loss_history, 'val_loss_history': val_loss_history}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, loader, cfg=None):
    """
    Evaluate the model.

    Returns dict with: mse, rmse, r2, mae
    """
    device = get_device()
    model.eval()
    criterion = nn.MSELoss()

    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            preds   = model(X_batch)
            all_preds.append(preds.cpu())
            all_targets.append(y_batch.cpu())

    y_pred = torch.cat(all_preds).squeeze()
    y_true = torch.cat(all_targets).squeeze()

    mse  = torch.mean((y_pred - y_true) ** 2).item()
    rmse = mse ** 0.5
    mae  = torch.mean(torch.abs(y_pred - y_true)).item()

    ss_res = torch.sum((y_true - y_pred) ** 2).item()
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0

    return {'mse': mse, 'rmse': rmse, 'r2': r2, 'mae': mae}


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict(model, x, cfg=None):
    """
    Run inference on a single window tensor x of shape (seq_len, 1)
    or a batch (batch, seq_len, 1).

    Returns predicted value(s) as a numpy array.
    """
    device = get_device()
    model.eval()

    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    if x.dim() == 2:
        x = x.unsqueeze(0)   # add batch dim

    x = x.to(device)
    with torch.no_grad():
        out = model(x)
    return out.cpu().numpy()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(outputs, cfg=None):
    """Save training curves and forecast plot."""
    loss_history     = outputs.get('loss_history',     [])
    val_loss_history = outputs.get('val_loss_history', [])

    # --- loss curve ---
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history,     label='Train MSE')
    plt.plot(val_loss_history, label='Val MSE')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('LSTM Time-Series Forecasting — Training Curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rnn_lvl5_loss.png'))
    plt.close()

    # --- forecast vs actual (validation set sample) ---
    if 'val_preds' in outputs and 'val_targets' in outputs:
        preds   = outputs['val_preds']
        targets = outputs['val_targets']
        n_show  = min(200, len(preds))

        plt.figure(figsize=(10, 4))
        plt.plot(targets[:n_show], label='Actual',    color='steelblue')
        plt.plot(preds[:n_show],   label='Predicted', color='orange', linestyle='--')
        plt.xlabel('Time step')
        plt.ylabel('Value')
        plt.title('LSTM Forecast vs Actual (first 200 validation steps)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'rnn_lvl5_forecast.png'))
        plt.close()

    # --- metrics JSON ---
    metrics_path = os.path.join(OUTPUT_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(
            {k: v for k, v in outputs.items()
             if not isinstance(v, (list, np.ndarray))},
            f, indent=2,
        )

    print(f'Artifacts saved to {OUTPUT_DIR}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 65)
    print('Task: rnn_lvl5_timeseries_forecast')
    print('LSTM Univariate Time-Series Forecasting on Synthetic Sine Wave')
    print('=' * 65)

    set_seed(42)
    device = get_device()
    print(f'Device: {device}')

    cfg = {
        'n_points':    1000,
        'window_size': 30,
        'train_ratio': 0.80,
        'batch_size':  32,
        'noise_std':   0.05,
        'hidden_size': 64,
        'num_layers':  2,
        'dropout':     0.2,
        'epochs':      30,
        'lr':          1e-3,
    }

    print('\nBuilding data loaders ...')
    train_loader, val_loader = make_dataloaders(cfg)
    print(f'  Train batches : {len(train_loader)}')
    print(f'  Val   batches : {len(val_loader)}')

    print('\nBuilding model ...')
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {n_params:,}')

    print('\nTraining ...')
    history = train(model, (train_loader, val_loader), cfg)

    print('\nEvaluating on TRAIN split ...')
    train_metrics = evaluate(model, train_loader, cfg)
    print(f'  MSE  : {train_metrics["mse"]:.6f}')
    print(f'  RMSE : {train_metrics["rmse"]:.6f}')
    print(f'  R2   : {train_metrics["r2"]:.4f}')

    print('\nEvaluating on VALIDATION split ...')
    val_metrics = evaluate(model, val_loader, cfg)
    print(f'  MSE  : {val_metrics["mse"]:.6f}')
    print(f'  RMSE : {val_metrics["rmse"]:.6f}')
    print(f'  R2   : {val_metrics["r2"]:.4f}')
    print(f'  MAE  : {val_metrics["mae"]:.6f}')

    # collect predictions for plot
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            p = model(X_b.to(device)).cpu().squeeze().numpy()
            t = y_b.squeeze().numpy()
            all_preds.extend(p.tolist() if p.ndim > 0 else [p.item()])
            all_targets.extend(t.tolist() if t.ndim > 0 else [t.item()])

    outputs = {
        **history,
        **{f'val_{k}': v for k, v in val_metrics.items()},
        'val_preds':   np.array(all_preds),
        'val_targets': np.array(all_targets),
    }

    # -----------------------------------------------------------------------
    # Quality thresholds
    # -----------------------------------------------------------------------
    print('\n' + '=' * 65)
    print('Quality Threshold Checks')
    print('=' * 65)

    exit_code = 0
    try:
        assert val_metrics['r2'] > 0.85, (
            f"Val R2 {val_metrics['r2']:.4f} < 0.85"
        )
        print(f"  PASS  Val R2 = {val_metrics['r2']:.4f} > 0.85")

        assert val_metrics['mse'] < 0.05, (
            f"Val MSE {val_metrics['mse']:.6f} >= 0.05"
        )
        print(f"  PASS  Val MSE = {val_metrics['mse']:.6f} < 0.05")

        final_loss  = history['loss_history'][-1]
        initial_loss = history['loss_history'][0]
        assert final_loss < initial_loss, (
            f"Train loss did not decrease: {initial_loss:.6f} -> {final_loss:.6f}"
        )
        print(f"  PASS  Train loss decreased: {initial_loss:.6f} -> {final_loss:.6f}")

        print('\n  ALL CHECKS PASSED — exit 0')

    except AssertionError as e:
        print(f'\n  FAIL: {e}')
        exit_code = 1

    save_artifacts(outputs, cfg)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

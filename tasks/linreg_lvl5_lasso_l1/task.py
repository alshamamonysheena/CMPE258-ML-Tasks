#!/usr/bin/env python3
"""
Task: linreg_lvl5_lasso_l1
Series: Linear Regression — Level 5
Algorithm: LASSO Regression (L1 Regularization) vs Ridge (L2) Comparison

Description:
    Implements polynomial regression with L1 (LASSO) regularization using
    PyTorch autograd, and compares it against L2 (Ridge) regularization.
    The existing linreg_lvl3 task covers Ridge/L2 only; this task introduces
    L1 regularization and demonstrates its sparsity-inducing property.

Mathematical Formulation:
    LASSO objective:
        J(theta) = MSE(theta) + lambda * sum_j |theta_j|

    Ridge objective (baseline):
        J(theta) = MSE(theta) + lambda * sum_j theta_j^2

    The key difference: L1 drives coefficients exactly to zero (sparsity),
    while L2 shrinks them toward zero but rarely eliminates them.

    Gradient of L1 term w.r.t. theta_j (sub-gradient):
        d/d(theta_j) lambda*|theta_j| = lambda * sign(theta_j)
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Required protocol functions
# ---------------------------------------------------------------------------

def get_task_metadata():
    return {
        'task_id':     'linreg_lvl5_lasso_l1',
        'series':      'Linear Regression',
        'level':       5,
        'algorithm':   'LASSO Regression (L1) vs Ridge (L2)',
        'description': (
            'Polynomial regression with L1 (LASSO) regularization using '
            'PyTorch autograd. Demonstrates sparsity-inducing property of '
            'L1 vs L2 (Ridge). New regularization method not covered in '
            'linreg_lvl3 which only covers Ridge/L2.'
        ),
        'loss_type':    'mse + l1_penalty',
        'optimization': 'Adam',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(cfg=None):
    """
    Generate a sparse-coefficient regression dataset to showcase LASSO.

    Data: X has 20 features, but only 4 have non-zero true coefficients.
    This mirrors a classic LASSO feature-selection scenario where the
    true model is sparse and LASSO should recover near-zero coefficients
    for the irrelevant features.

    True coefficients: [3, -2, 1.5, 0.8, 0, 0, ..., 0]

    cfg keys (optional):
        n_samples    (int)   default 400
        n_features   (int)   default 20  (16 are pure noise)
        n_informative(int)   default 4   (features with true nonzero coef)
        train_ratio  (float) default 0.80
        batch_size   (int)   default 32
        noise_std    (float) default 0.3

    Returns:
        train_loader, val_loader, X_train, X_val, y_train, y_val
    """
    cfg = cfg or {}
    n_samples     = cfg.get('n_samples',     400)
    n_features    = cfg.get('n_features',    20)
    n_informative = cfg.get('n_informative', 4)
    train_ratio   = cfg.get('train_ratio',   0.80)
    batch_size    = cfg.get('batch_size',    32)
    noise_std     = cfg.get('noise_std',     0.3)

    # True sparse weight vector
    true_w = np.zeros(n_features, dtype=np.float32)
    true_w[:n_informative] = [3.0, -2.0, 1.5, 0.8][:n_informative]

    X_np = np.random.randn(n_samples, n_features).astype(np.float32)
    y_np = (X_np @ true_w
            + np.random.normal(0, noise_std, n_samples)).astype(np.float32)

    # Shuffle and split
    idx = np.random.permutation(n_samples)
    X_np, y_np = X_np[idx], y_np[idx]

    # Standardise
    X_np = (X_np - X_np.mean(0)) / (X_np.std(0) + 1e-8)
    y_np = (y_np - y_np.mean()) / (y_np.std() + 1e-8)

    X = torch.tensor(X_np)
    y = torch.tensor(y_np).unsqueeze(1)

    n_train = int(n_samples * train_ratio)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]

    train_ds = TensorDataset(X_train, y_train)
    val_ds   = TensorDataset(X_val,   y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LinearModel(nn.Module):
    """Simple linear model: y = X @ w + b."""

    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.linear(x)


def build_model(cfg=None):
    cfg = cfg or {}
    n_features = cfg.get('n_features', 20)
    model = LinearModel(in_features=n_features)
    return model.to(get_device())


# ---------------------------------------------------------------------------
# Training (supports 'l1' and 'l2' penalty mode)
# ---------------------------------------------------------------------------

def _l1_penalty(model):
    """Sum of absolute values of all weight parameters (bias excluded)."""
    return sum(p.abs().sum() for name, p in model.named_parameters()
               if 'weight' in name)


def _l2_penalty(model):
    """Sum of squared values of all weight parameters (bias excluded)."""
    return sum((p ** 2).sum() for name, p in model.named_parameters()
               if 'weight' in name)


def train(model, loaders, cfg=None):
    """
    Train with L1 (LASSO) regularization.

    cfg keys:
        epochs      default 200
        lr          default 1e-3
        lam         regularisation strength  default 1e-3
        penalty     'l1' or 'l2'            default 'l1'

    Returns dict with loss_history, val_loss_history.
    """
    cfg = cfg or {}
    epochs   = cfg.get('epochs',   200)
    lr       = cfg.get('lr',       1e-3)
    lam      = cfg.get('lam',      1e-3)
    penalty  = cfg.get('penalty',  'l1')

    train_loader, val_loader = loaders
    device    = get_device()
    model.to(device)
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
            y_pred   = model(X_batch)
            mse_loss = criterion(y_pred, y_batch)

            reg = _l1_penalty(model) if penalty == 'l1' else _l2_penalty(model)
            loss = mse_loss + lam * reg

            loss.backward()
            optimizer.step()

            total_loss += mse_loss.item()   # track pure MSE for comparability
            n_batches  += 1

        avg_loss = total_loss / n_batches
        loss_history.append(avg_loss)

        val_m = evaluate(model, val_loader, cfg)
        val_loss_history.append(val_m['mse'])

        if (epoch + 1) % 40 == 0:
            print(
                f'Epoch [{epoch+1:3d}/{epochs}]  '
                f'Train MSE: {avg_loss:.4f}  '
                f'Val MSE: {val_m["mse"]:.4f}  '
                f'Val R2: {val_m["r2"]:.4f}'
            )

    return {'loss_history': loss_history, 'val_loss_history': val_loss_history}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, loader, cfg=None):
    """
    Compute MSE, RMSE, R2, MAE, and sparsity on validation data.

    Returns dict with mse, rmse, r2, mae, sparsity_ratio.
    """
    device = get_device()
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds = model(X_batch.to(device)).cpu()
            all_preds.append(preds)
            all_targets.append(y_batch)

    y_pred = torch.cat(all_preds).squeeze()
    y_true = torch.cat(all_targets).squeeze()

    mse  = torch.mean((y_pred - y_true) ** 2).item()
    rmse = mse ** 0.5
    mae  = torch.mean(torch.abs(y_pred - y_true)).item()

    ss_res = torch.sum((y_true - y_pred) ** 2).item()
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0

    # Sparsity: fraction of weights with |w| < 0.05, and L1 norm of weights
    weights  = torch.cat([p.detach().cpu().flatten()
                          for name, p in model.named_parameters()
                          if 'weight' in name])
    sparsity  = (weights.abs() < 0.05).float().mean().item()
    l1_norm   = weights.abs().sum().item()

    return {
        'mse': mse, 'rmse': rmse, 'r2': r2,
        'mae': mae, 'sparsity_ratio': sparsity, 'l1_norm': l1_norm,
    }


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict(model, x, cfg=None):
    """
    x: numpy array or tensor of shape (N, poly_degree).
    Returns numpy array of predictions.
    """
    device = get_device()
    model.eval()
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    x = x.to(device)
    with torch.no_grad():
        return model(x).cpu().numpy()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(outputs, cfg=None):
    """Save loss curves, coefficient comparison, and metrics JSON."""

    # --- loss curve ---
    plt.figure(figsize=(8, 4))
    plt.plot(outputs.get('loss_history',     []), label='Train MSE (LASSO)')
    plt.plot(outputs.get('val_loss_history', []), label='Val MSE (LASSO)')
    if 'ridge_val_loss_history' in outputs:
        plt.plot(outputs['ridge_val_loss_history'], label='Val MSE (Ridge)',
                 linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.title('LASSO vs Ridge — Validation MSE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'linreg_lvl5_loss.png'))
    plt.close()

    # --- coefficient comparison ---
    if 'lasso_weights' in outputs and 'ridge_weights' in outputs:
        lw  = outputs['lasso_weights']
        rw  = outputs['ridge_weights']
        idx = np.arange(len(lw))
        width = 0.35

        plt.figure(figsize=(max(10, len(lw)), 4))
        plt.bar(idx - width / 2, lw, width, label='LASSO (L1)', color='steelblue')
        plt.bar(idx + width / 2, rw, width, label='Ridge (L2)', color='orange')
        plt.axhline(0, color='black', linewidth=0.8)
        plt.xlabel('Feature index (first 4 are informative, rest are noise)')
        plt.ylabel('Coefficient value')
        plt.title('LASSO vs Ridge — Learned Coefficients\n'
                  'LASSO drives noise-feature weights toward/to zero (sparsity)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'linreg_lvl5_coefficients.png'))
        plt.close()

    metrics = {k: v for k, v in outputs.items()
               if not isinstance(v, (list, np.ndarray))}
    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'Artifacts saved to {OUTPUT_DIR}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 65)
    print('Task: linreg_lvl5_lasso_l1')
    print('LASSO (L1) Regression vs Ridge (L2) — Sparsity Demo')
    print('=' * 65)

    set_seed(42)
    device = get_device()
    print(f'Device: {device}')

    cfg = {
        'n_samples':     400,
        'n_features':    20,
        'n_informative': 4,
        'train_ratio':   0.80,
        'batch_size':    32,
        'noise_std':     0.3,
        'epochs':        300,
        'lr':            1e-3,
        'lam':           0.02,   # strong enough for L1 sparsity
    }

    print('\nBuilding data loaders ...')
    train_loader, val_loader, X_tr, X_val, y_tr, y_val = make_dataloaders(cfg)
    print(f'  Train samples : {len(X_tr)}')
    print(f'  Val   samples : {len(X_val)}')
    print(f'  Features      : {cfg["n_features"]} ({cfg["n_informative"]} informative, rest noise)')

    # ── LASSO (L1) ──────────────────────────────────────────────────────────
    print('\n--- Training LASSO (L1) model ---')
    lasso_model = build_model(cfg)
    lasso_cfg = {**cfg, 'penalty': 'l1'}
    lasso_history = train(lasso_model, (train_loader, val_loader), lasso_cfg)

    print('\nEvaluating LASSO on TRAIN split ...')
    lasso_train_m = evaluate(lasso_model, train_loader, lasso_cfg)
    print(f'  MSE: {lasso_train_m["mse"]:.4f}  R2: {lasso_train_m["r2"]:.4f}  '
          f'Sparsity: {lasso_train_m["sparsity_ratio"]:.2%}')

    print('\nEvaluating LASSO on VALIDATION split ...')
    lasso_val_m = evaluate(lasso_model, val_loader, lasso_cfg)
    print(f'  MSE: {lasso_val_m["mse"]:.4f}  R2: {lasso_val_m["r2"]:.4f}  '
          f'Sparsity: {lasso_val_m["sparsity_ratio"]:.2%}')

    # ── Ridge (L2) baseline ─────────────────────────────────────────────────
    print('\n--- Training Ridge (L2) baseline ---')
    set_seed(42)
    ridge_model = build_model(cfg)
    ridge_cfg = {**cfg, 'penalty': 'l2'}
    ridge_history = train(ridge_model, (train_loader, val_loader), ridge_cfg)

    print('\nEvaluating Ridge on VALIDATION split ...')
    ridge_val_m = evaluate(ridge_model, val_loader, ridge_cfg)
    print(f'  MSE: {ridge_val_m["mse"]:.4f}  R2: {ridge_val_m["r2"]:.4f}  '
          f'Sparsity: {ridge_val_m["sparsity_ratio"]:.2%}')

    # extract learned weights for plot
    lasso_weights = (lasso_model.linear.weight.detach().cpu().numpy().flatten())
    ridge_weights = (ridge_model.linear.weight.detach().cpu().numpy().flatten())

    print('\nLearned LASSO weights:', np.round(lasso_weights, 4))
    print('Learned Ridge weights:', np.round(ridge_weights, 4))

    # -----------------------------------------------------------------------
    # Quality threshold checks
    # -----------------------------------------------------------------------
    print('\n' + '=' * 65)
    print('Quality Threshold Checks')
    print('=' * 65)

    exit_code = 0
    try:
        assert lasso_val_m['r2'] > 0.90, (
            f"LASSO Val R2 {lasso_val_m['r2']:.4f} < 0.90"
        )
        print(f"  PASS  LASSO Val R2 = {lasso_val_m['r2']:.4f} > 0.90")

        assert lasso_val_m['mse'] < 5.0, (
            f"LASSO Val MSE {lasso_val_m['mse']:.4f} >= 5.0"
        )
        print(f"  PASS  LASSO Val MSE = {lasso_val_m['mse']:.4f} < 5.0")

        # L1 (LASSO) directly penalises the L1 norm so its weight L1 norm
        # must be <= Ridge's L1 norm when trained with same lambda.
        assert lasso_val_m['l1_norm'] <= ridge_val_m['l1_norm'], (
            f"LASSO L1-norm {lasso_val_m['l1_norm']:.4f} "
            f"not <= Ridge L1-norm {ridge_val_m['l1_norm']:.4f}"
        )
        print(
            f"  PASS  LASSO L1-norm ({lasso_val_m['l1_norm']:.4f}) "
            f"<= Ridge L1-norm ({ridge_val_m['l1_norm']:.4f})  ← sparser solution"
        )

        # Also verify LASSO sparsity is meaningful (some weights near zero)
        assert lasso_val_m['sparsity_ratio'] > 0.50, (
            f"LASSO sparsity {lasso_val_m['sparsity_ratio']:.2%} <= 0.50 "
            f"(expected most noise-feature weights to be near zero)"
        )
        print(
            f"  PASS  LASSO sparsity ({lasso_val_m['sparsity_ratio']:.2%}) "
            f"> 50% — noise features successfully zeroed out"
        )

        # Training loss must decrease
        assert lasso_history['loss_history'][-1] < lasso_history['loss_history'][0], \
            'LASSO training loss did not decrease'
        print('  PASS  LASSO training loss decreased')

        print('\n  ALL CHECKS PASSED — exit 0')

    except AssertionError as e:
        print(f'\n  FAIL: {e}')
        exit_code = 1

    outputs = {
        **lasso_history,
        'ridge_val_loss_history':  ridge_history['val_loss_history'],
        'lasso_weights':           lasso_weights,
        'ridge_weights':           ridge_weights,
        'lasso_val_r2':            lasso_val_m['r2'],
        'lasso_val_mse':           lasso_val_m['mse'],
        'lasso_sparsity':          lasso_val_m['sparsity_ratio'],
        'lasso_l1_norm':           lasso_val_m['l1_norm'],
        'ridge_val_r2':            ridge_val_m['r2'],
        'ridge_sparsity':          ridge_val_m['sparsity_ratio'],
        'ridge_l1_norm':           ridge_val_m['l1_norm'],
    }
    save_artifacts(outputs, cfg)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

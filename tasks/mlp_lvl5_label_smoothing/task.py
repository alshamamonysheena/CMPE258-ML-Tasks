#!/usr/bin/env python3
"""
Task: mlp_lvl5_label_smoothing
Series: Neural Networks (MLP) — Level 5
Algorithm: MLP Classifier with Label Smoothing Regularization

Description:
    Implements a multi-layer perceptron classifier for a synthetic
    multi-class dataset and demonstrates label smoothing as a
    regularisation technique. The existing MLP series (levels 1-4)
    covers manual backprop, autograd modules, LR schedulers/AMP/
    checkpointing, and hyperparameter search — none of which uses
    label smoothing. This task introduces label smoothing as a new
    training feature and quantitatively shows its benefits.

Mathematical Formulation:
    Standard cross-entropy:
        L_CE = -sum_c y_c * log(p_c)
        where y_c in {0, 1} (one-hot)

    Label-smoothed cross-entropy (epsilon = smoothing parameter):
        y_c_smooth = (1 - epsilon) * y_c + epsilon / K
        L_LS = -sum_c y_c_smooth * log(p_c)

    Interpretation:
        Label smoothing prevents the model from being overconfident by
        distributing a small probability mass epsilon across all K classes,
        even for the true class. This reduces over-fitting and improves
        calibration.

    Equivalently:
        L_LS = (1 - epsilon) * L_CE + epsilon * H_uniform
        where H_uniform = log(K) (entropy of uniform distribution)
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_classification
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
        'task_id':     'mlp_lvl5_label_smoothing',
        'series':      'Neural Networks (MLP)',
        'level':       5,
        'algorithm':   'MLP with Label Smoothing',
        'description': (
            'MLP multi-class classifier trained with label smoothing regularisation. '
            'New training feature not covered in existing MLP series (levels 1-4). '
            'Compares smoothed vs hard-target training: lower over-confidence, '
            'better calibration.'
        ),
        'num_classes': 5,
        'loss_type':    'label_smoothed_cross_entropy',
        'optimization': 'Adam',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# Custom Label-Smoothing Loss
# ---------------------------------------------------------------------------

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy with label smoothing.

    y_smooth = (1 - eps) * one_hot(y) + eps / K

    Parameters
    ----------
    num_classes : int
    smoothing   : float  epsilon in [0, 1)  (0 = standard CE)
    """

    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing   = smoothing

    def forward(self, logits, targets):
        """
        logits  : (N, K)
        targets : (N,) integer class indices
        """
        log_probs   = nn.functional.log_softmax(logits, dim=-1)
        n, k        = logits.shape

        # Hard (one-hot) part
        nll_loss    = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)

        # Smooth part: uniform distribution over all K classes
        smooth_loss = -log_probs.mean(dim=-1)

        loss = (1.0 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def make_dataloaders(cfg=None):
    """
    Generate a synthetic multi-class classification dataset.

    cfg keys (optional):
        n_samples    default 2000
        n_features   default 20
        n_classes    default 5
        train_ratio  default 0.80
        batch_size   default 64

    Returns:
        train_loader, val_loader
    """
    cfg = cfg or {}
    n_samples   = cfg.get('n_samples',   2000)
    n_features  = cfg.get('n_features',  20)
    n_classes   = cfg.get('n_classes',   5)
    train_ratio = cfg.get('train_ratio', 0.80)
    batch_size  = cfg.get('batch_size',  64)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=15,
        n_redundant=3,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=42,
    )

    # Standardise
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    n_train = int(n_samples * train_ratio)
    X_train, X_val = X_t[:n_train], X_t[n_train:]
    y_train, y_val = y_t[:n_train], y_t[n_train:]

    train_ds = TensorDataset(X_train, y_train)
    val_ds   = TensorDataset(X_val,   y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Configurable MLP for multi-class classification."""

    def __init__(self, in_features, hidden_sizes, num_classes, dropout=0.3):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(cfg=None):
    cfg = cfg or {}
    model = MLP(
        in_features=cfg.get('n_features',    20),
        hidden_sizes=cfg.get('hidden_sizes', [128, 64]),
        num_classes=cfg.get('n_classes',     5),
        dropout=cfg.get('dropout',           0.3),
    )
    return model.to(get_device())


# ---------------------------------------------------------------------------
# Training (supports both label-smoothed and standard CE for comparison)
# ---------------------------------------------------------------------------

def train(model, loaders, cfg=None):
    """
    Train the MLP.

    cfg keys:
        epochs      default 50
        lr          default 1e-3
        smoothing   label-smoothing epsilon  default 0.1
                    (set to 0.0 for standard CE)
        n_classes   default 5

    Returns dict with loss_history, val_loss_history, val_acc_history.
    """
    cfg = cfg or {}
    epochs    = cfg.get('epochs',    50)
    lr        = cfg.get('lr',        1e-3)
    smoothing = cfg.get('smoothing', 0.1)
    n_classes = cfg.get('n_classes', 5)

    train_loader, val_loader = loaders
    device    = get_device()
    criterion = LabelSmoothingCrossEntropy(n_classes, smoothing=smoothing)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history     = []
    val_loss_history = []
    val_acc_history  = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches
        loss_history.append(avg_loss)

        val_m = evaluate(model, val_loader, cfg)
        val_loss_history.append(val_m['loss'])
        val_acc_history.append(val_m['accuracy'])

        if (epoch + 1) % 10 == 0:
            print(
                f'Epoch [{epoch+1:2d}/{epochs}]  '
                f'Train Loss: {avg_loss:.4f}  '
                f'Val Loss: {val_m["loss"]:.4f}  '
                f'Val Acc: {val_m["accuracy"]:.4f}'
            )

    return {
        'loss_history':     loss_history,
        'val_loss_history': val_loss_history,
        'val_acc_history':  val_acc_history,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, loader, cfg=None):
    """
    Compute loss, accuracy, MSE, R2, macro-F1, and mean max-probability
    (confidence calibration proxy).

    MSE and R2 follow the protocol standard: computed between softmax
    probabilities and one-hot encoded targets (same approach as logreg_lvl1).

    Returns dict with: loss, accuracy, mse, r2, macro_f1, mean_confidence.
    """
    cfg       = cfg or {}
    n_classes = cfg.get('n_classes', 5)

    device    = get_device()
    model.eval()
    # evaluation always uses standard CE (no smoothing) for fair comparison
    criterion = LabelSmoothingCrossEntropy(n_classes, smoothing=0.0)

    total_loss    = 0.0
    n_batches     = 0
    correct       = 0
    total         = 0
    all_preds     = []
    all_labels    = []
    all_max_probs = []
    all_probs     = []     # softmax probabilities for MSE / R2
    all_onehot    = []     # one-hot targets for MSE / R2

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            total_loss += loss.item()
            n_batches  += 1

            probs   = torch.softmax(logits, dim=-1)
            preds   = probs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total   += y_batch.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y_batch.cpu().tolist())
            all_max_probs.extend(probs.max(dim=1).values.cpu().tolist())

            # one-hot encode for MSE / R2
            onehot = torch.zeros_like(probs)
            onehot.scatter_(1, y_batch.unsqueeze(1), 1.0)
            all_probs.append(probs.cpu())
            all_onehot.append(onehot.cpu())

    avg_loss        = total_loss / n_batches
    accuracy        = correct / total
    mean_confidence = float(np.mean(all_max_probs))

    # MSE and R2 between softmax probs and one-hot targets
    y_prob   = torch.cat(all_probs)    # (N, K)
    y_onehot = torch.cat(all_onehot)   # (N, K)

    mse    = torch.mean((y_prob - y_onehot) ** 2).item()
    ss_res = torch.sum((y_onehot - y_prob) ** 2).item()
    ss_tot = torch.sum((y_onehot - y_onehot.mean()) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0

    # Macro F1 (manual)
    tp = np.zeros(n_classes)
    fp = np.zeros(n_classes)
    fn = np.zeros(n_classes)
    for t, p in zip(all_labels, all_preds):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    precision = tp / np.maximum(tp + fp, 1)
    recall    = tp / np.maximum(tp + fn, 1)
    f1_per    = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    macro_f1  = float(f1_per.mean())

    return {
        'loss':            avg_loss,
        'accuracy':        accuracy,
        'mse':             mse,
        'r2':              r2,
        'macro_f1':        macro_f1,
        'mean_confidence': mean_confidence,
    }


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict(model, x, cfg=None):
    """
    x: numpy array or tensor shape (N, n_features).
    Returns predicted class indices as numpy array.
    """
    device = get_device()
    model.eval()
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    x = x.to(device)
    with torch.no_grad():
        return model(x).argmax(dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(outputs, cfg=None):
    """Save training curves and metrics JSON."""

    # --- loss / accuracy curves ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(outputs.get('loss_history',     []), label='Train (LS)')
    axes[0].plot(outputs.get('val_loss_history', []), label='Val   (LS)')
    if 'baseline_val_loss_history' in outputs:
        axes[0].plot(outputs['baseline_val_loss_history'],
                     linestyle='--', label='Val (no smooth)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('CE Loss')
    axes[0].set_title('MLP Label Smoothing — Loss Curves')
    axes[0].legend()

    axes[1].plot(outputs.get('val_acc_history', []),           label='LS model')
    if 'baseline_val_acc_history' in outputs:
        axes[1].plot(outputs['baseline_val_acc_history'],
                     linestyle='--', label='Baseline')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'mlp_lvl5_training.png'))
    plt.close()

    # --- confidence histogram ---
    if 'ls_confidence' in outputs and 'baseline_confidence' in outputs:
        plt.figure(figsize=(7, 4))
        plt.axvline(outputs['ls_confidence'],       color='steelblue',
                    linewidth=2, label=f'LS mean conf = {outputs["ls_confidence"]:.3f}')
        plt.axvline(outputs['baseline_confidence'], color='orange', linestyle='--',
                    linewidth=2,
                    label=f'Baseline mean conf = {outputs["baseline_confidence"]:.3f}')
        plt.xlabel('Mean max-class probability')
        plt.title('Confidence Calibration: LS vs Baseline\n'
                  '(lower mean confidence = less over-confident)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'mlp_lvl5_calibration.png'))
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
    print('Task: mlp_lvl5_label_smoothing')
    print('MLP Multi-Class Classifier with Label Smoothing Regularization')
    print('=' * 65)

    set_seed(42)
    device = get_device()
    print(f'Device: {device}')

    cfg = {
        'n_samples':    2000,
        'n_features':   20,
        'n_classes':    5,
        'train_ratio':  0.80,
        'batch_size':   64,
        'hidden_sizes': [128, 64],
        'dropout':      0.3,
        'epochs':       50,
        'lr':           1e-3,
        'smoothing':    0.1,
    }

    print('\nBuilding data loaders ...')
    train_loader, val_loader = make_dataloaders(cfg)
    print(f'  Train batches : {len(train_loader)}')
    print(f'  Val   batches : {len(val_loader)}')

    # ── Label-smoothed model ─────────────────────────────────────────────────
    print(f'\n--- Training with Label Smoothing (eps={cfg["smoothing"]}) ---')
    ls_model   = build_model(cfg)
    ls_history = train(ls_model, (train_loader, val_loader), cfg)

    print('\nEvaluating LS model on TRAIN split ...')
    ls_train_m = evaluate(ls_model, train_loader, cfg)
    print(f'  Acc: {ls_train_m["accuracy"]:.4f}  F1: {ls_train_m["macro_f1"]:.4f}  '
          f'MSE: {ls_train_m["mse"]:.4f}  R2: {ls_train_m["r2"]:.4f}  '
          f'Confidence: {ls_train_m["mean_confidence"]:.4f}')

    print('\nEvaluating LS model on VALIDATION split ...')
    ls_val_m = evaluate(ls_model, val_loader, cfg)
    print(f'  Acc: {ls_val_m["accuracy"]:.4f}  F1: {ls_val_m["macro_f1"]:.4f}  '
          f'MSE: {ls_val_m["mse"]:.4f}  R2: {ls_val_m["r2"]:.4f}  '
          f'Confidence: {ls_val_m["mean_confidence"]:.4f}')

    # ── Baseline (no smoothing) ──────────────────────────────────────────────
    print('\n--- Training Baseline (no label smoothing) ---')
    set_seed(42)
    base_cfg     = {**cfg, 'smoothing': 0.0}
    base_model   = build_model(base_cfg)
    base_history = train(base_model, (train_loader, val_loader), base_cfg)

    print('\nEvaluating baseline on VALIDATION split ...')
    base_val_m = evaluate(base_model, val_loader, base_cfg)
    print(f'  Acc: {base_val_m["accuracy"]:.4f}  F1: {base_val_m["macro_f1"]:.4f}  '
          f'MSE: {base_val_m["mse"]:.4f}  R2: {base_val_m["r2"]:.4f}  '
          f'Confidence: {base_val_m["mean_confidence"]:.4f}')

    # -----------------------------------------------------------------------
    # Quality threshold checks
    # -----------------------------------------------------------------------
    print('\n' + '=' * 65)
    print('Quality Threshold Checks')
    print('=' * 65)

    exit_code = 0
    try:
        assert ls_val_m['accuracy'] > 0.70, (
            f"LS Val accuracy {ls_val_m['accuracy']:.4f} < 0.70"
        )
        print(f"  PASS  LS Val accuracy = {ls_val_m['accuracy']:.4f} > 0.70")

        assert ls_val_m['macro_f1'] > 0.70, (
            f"LS Val macro-F1 {ls_val_m['macro_f1']:.4f} < 0.70"
        )
        print(f"  PASS  LS Val macro-F1 = {ls_val_m['macro_f1']:.4f} > 0.70")

        # Label smoothing should reduce over-confidence (lower mean max-prob)
        assert ls_val_m['mean_confidence'] < base_val_m['mean_confidence'], (
            f"LS confidence ({ls_val_m['mean_confidence']:.4f}) not less than "
            f"baseline ({base_val_m['mean_confidence']:.4f})"
        )
        print(
            f"  PASS  LS confidence ({ls_val_m['mean_confidence']:.4f}) < "
            f"baseline ({base_val_m['mean_confidence']:.4f})  ← less over-confident"
        )

        assert ls_history['loss_history'][-1] < ls_history['loss_history'][0], \
            'LS training loss did not decrease'
        print('  PASS  LS training loss decreased')

        print('\n  ALL CHECKS PASSED — exit 0')

    except AssertionError as e:
        print(f'\n  FAIL: {e}')
        exit_code = 1

    outputs = {
        **ls_history,
        'baseline_val_loss_history': base_history['val_loss_history'],
        'baseline_val_acc_history':  base_history['val_acc_history'],
        'ls_val_accuracy':       ls_val_m['accuracy'],
        'ls_val_macro_f1':       ls_val_m['macro_f1'],
        'ls_val_mse':            ls_val_m['mse'],
        'ls_val_r2':             ls_val_m['r2'],
        'ls_confidence':         ls_val_m['mean_confidence'],
        'baseline_val_accuracy': base_val_m['accuracy'],
        'baseline_val_macro_f1': base_val_m['macro_f1'],
        'baseline_val_mse':      base_val_m['mse'],
        'baseline_val_r2':       base_val_m['r2'],
        'baseline_confidence':   base_val_m['mean_confidence'],
    }
    save_artifacts(outputs, cfg)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

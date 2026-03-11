#!/usr/bin/env python3
"""
Task: cnn_lvl5_fashionmnist
Series: Convolutional Neural Networks — Level 5
Algorithm: CNN Classifier on FashionMNIST (new dataset)

Description:
    Trains a convolutional neural network on the FashionMNIST dataset —
    a drop-in, harder replacement for MNIST featuring 10 classes of clothing
    items. The existing CNN series (cnn_lvl2_lenet_mnist) covers MNIST;
    this task introduces FashionMNIST as a new, more challenging dataset
    with the same dimensionality, plus batch normalisation and a confusion
    matrix artifact.

    FashionMNIST classes:
        0 T-shirt/top  1 Trouser  2 Pullover  3 Dress  4 Coat
        5 Sandal       6 Shirt    7 Sneaker   8 Bag    9 Ankle boot

Architecture:
    Conv(1→32, 3×3) → BN → ReLU → MaxPool(2)
    Conv(32→64, 3×3) → BN → ReLU → MaxPool(2)
    Flatten → FC(64*5*5 → 256) → BN → ReLU → Dropout(0.4)
    FC(256 → 10)

    Loss: CrossEntropyLoss
    Optimizer: Adam with StepLR scheduler
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot',
]


# ---------------------------------------------------------------------------
# Required protocol functions
# ---------------------------------------------------------------------------

def get_task_metadata():
    return {
        'task_id':     'cnn_lvl5_fashionmnist',
        'series':      'Convolutional Neural Networks',
        'level':       5,
        'algorithm':   'CNN Classifier on FashionMNIST',
        'description': (
            'LeNet-style CNN with batch normalisation trained on FashionMNIST. '
            'New dataset not covered in existing CNN series (cnn_lvl2 covers MNIST). '
            'FashionMNIST is harder (10 clothing classes, higher inter-class similarity).'
        ),
        'num_classes': 10,
        'loss_type':    'cross_entropy',
        'optimization': 'Adam + StepLR',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(cfg=None):
    """
    Download (if needed) and return FashionMNIST train / val DataLoaders.

    cfg keys (optional):
        batch_size  default 64
        val_split   fraction of train set used for validation  default 0.10
        data_dir    default next to task.py

    Returns:
        train_loader, val_loader
    """
    cfg        = cfg or {}
    batch_size = cfg.get('batch_size', 64)
    val_split  = cfg.get('val_split',  0.10)
    data_dir   = cfg.get('data_dir',   DATA_DIR)

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(28, padding=2),
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),   # FashionMNIST channel stats
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    full_train = torchvision.datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform_train,
    )
    n_val   = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val

    train_set, val_set_raw = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    # Apply non-augmented transform to val split
    val_set_raw.dataset = torchvision.datasets.FashionMNIST(
        root=data_dir, train=True, download=False, transform=transform_val,
    )

    train_loader = DataLoader(train_set,   batch_size=batch_size,
                               shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_set_raw, batch_size=batch_size,
                               shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FashionCNN(nn.Module):
    """
    Conv → BN → ReLU → Pool (×2) → FC → BN → ReLU → Dropout → FC
    """

    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # 14×14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # 7×7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg=None):
    cfg     = cfg or {}
    model   = FashionCNN(num_classes=10, dropout=cfg.get('dropout', 0.4))
    device  = get_device()
    return model.to(device)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, loaders, cfg=None):
    """
    Train the FashionCNN.

    cfg keys:
        epochs          default 15
        lr              default 1e-3
        step_size       LR decay every N epochs  default 5
        gamma           LR decay factor          default 0.5

    Returns dict with loss_history, val_loss_history, val_acc_history.
    """
    cfg = cfg or {}
    epochs    = cfg.get('epochs',    15)
    lr        = cfg.get('lr',        1e-3)
    step_size = cfg.get('step_size', 5)
    gamma     = cfg.get('gamma',     0.5)

    train_loader, val_loader = loaders
    device    = get_device()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size,
                                           gamma=gamma)

    loss_history     = []
    val_loss_history = []
    val_acc_history  = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / n_batches
        loss_history.append(avg_loss)

        val_m = evaluate(model, val_loader, cfg)
        val_loss_history.append(val_m['loss'])
        val_acc_history.append(val_m['accuracy'])

        print(
            f'Epoch [{epoch+1:2d}/{epochs}]  '
            f'Train Loss: {avg_loss:.4f}  '
            f'Val Loss: {val_m["loss"]:.4f}  '
            f'Val Acc: {val_m["accuracy"]:.4f}  '
            f'LR: {scheduler.get_last_lr()[0]:.5f}'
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
    Compute loss, accuracy, MSE, R2, per-class accuracy, and confusion matrix.

    MSE and R2 follow the protocol standard: computed between softmax
    probabilities and one-hot encoded targets (same approach as logreg_lvl1).

    Returns dict with: loss, accuracy, mse, r2, per_class_acc, confusion_matrix.
    """
    device    = get_device()
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss   = 0.0
    n_batches    = 0
    correct      = 0
    total        = 0
    all_preds    = []
    all_labels   = []
    all_probs    = []      # softmax probabilities for MSE / R2
    all_onehot   = []      # one-hot targets for MSE / R2

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss   = criterion(logits, labels)
            total_loss += loss.item()
            n_batches  += 1

            probs  = torch.softmax(logits, dim=1)          # (B, 10)
            preds  = probs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            # one-hot encode labels for MSE / R2 computation
            onehot = torch.zeros_like(probs)
            onehot.scatter_(1, labels.unsqueeze(1), 1.0)
            all_probs.append(probs.cpu())
            all_onehot.append(onehot.cpu())

    avg_loss = total_loss / n_batches
    accuracy = correct / total

    # MSE and R2 between softmax probs and one-hot targets
    y_prob   = torch.cat(all_probs)    # (N, 10)
    y_onehot = torch.cat(all_onehot)   # (N, 10)

    mse = torch.mean((y_prob - y_onehot) ** 2).item()

    ss_res = torch.sum((y_onehot - y_prob) ** 2).item()
    ss_tot = torch.sum((y_onehot - y_onehot.mean()) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0

    # confusion matrix (10×10)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)

    return {
        'loss':             avg_loss,
        'accuracy':         accuracy,
        'mse':              mse,
        'r2':               r2,
        'per_class_acc':    per_class_acc.tolist(),
        'confusion_matrix': cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict(model, x, cfg=None):
    """
    x: tensor or numpy array of shape (N, 1, 28, 28) or (1, 28, 28).
    Returns predicted class indices as numpy array.
    """
    device = get_device()
    model.eval()
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
    return logits.argmax(dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(outputs, cfg=None):
    """Save training curves, confusion matrix, and metrics JSON."""

    # --- training curves ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(outputs.get('loss_history',     []), label='Train')
    axes[0].plot(outputs.get('val_loss_history', []), label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Curves — FashionMNIST CNN')
    axes[0].legend()

    axes[1].plot(outputs.get('val_acc_history', []), color='green', label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cnn_lvl5_training.png'))
    plt.close()

    # --- confusion matrix ---
    if 'confusion_matrix' in outputs:
        cm = np.array(outputs['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix — FashionMNIST')
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        fontsize=7,
                        color='white' if cm[i, j] > cm.max() * 0.5 else 'black')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'cnn_lvl5_confusion_matrix.png'))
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
    print('Task: cnn_lvl5_fashionmnist')
    print('CNN Classifier on FashionMNIST (10-class clothing dataset)')
    print('=' * 65)

    set_seed(42)
    device = get_device()
    print(f'Device: {device}')

    cfg = {
        'batch_size': 64,
        'val_split':  0.10,
        'dropout':    0.4,
        'epochs':     15,
        'lr':         1e-3,
        'step_size':  5,
        'gamma':      0.5,
    }

    print('\nDownloading / loading FashionMNIST ...')
    train_loader, val_loader = make_dataloaders(cfg)
    print(f'  Train batches : {len(train_loader)}')
    print(f'  Val   batches : {len(val_loader)}')

    print('\nBuilding model ...')
    model   = build_model(cfg)
    n_param = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {n_param:,}')

    print('\nTraining ...')
    history = train(model, (train_loader, val_loader), cfg)

    print('\nEvaluating on TRAIN split ...')
    train_m = evaluate(model, train_loader, cfg)
    print(f'  Loss: {train_m["loss"]:.4f}  Accuracy: {train_m["accuracy"]:.4f}  '
          f'MSE: {train_m["mse"]:.4f}  R2: {train_m["r2"]:.4f}')

    print('\nEvaluating on VALIDATION split ...')
    val_m = evaluate(model, val_loader, cfg)
    print(f'  Loss: {val_m["loss"]:.4f}  Accuracy: {val_m["accuracy"]:.4f}  '
          f'MSE: {val_m["mse"]:.4f}  R2: {val_m["r2"]:.4f}')

    print('\nPer-class accuracy:')
    for i, (cls, acc) in enumerate(zip(CLASS_NAMES, val_m['per_class_acc'])):
        print(f'  {i:2d} {cls:<15s} : {acc:.4f}')

    # -----------------------------------------------------------------------
    # Quality threshold checks
    # -----------------------------------------------------------------------
    print('\n' + '=' * 65)
    print('Quality Threshold Checks')
    print('=' * 65)

    exit_code = 0
    try:
        assert val_m['accuracy'] > 0.85, (
            f"Val accuracy {val_m['accuracy']:.4f} < 0.85"
        )
        print(f"  PASS  Val accuracy = {val_m['accuracy']:.4f} > 0.85")

        min_class_acc = min(val_m['per_class_acc'])
        assert min_class_acc > 0.60, (
            f"Worst-class accuracy {min_class_acc:.4f} < 0.60"
        )
        print(f"  PASS  Min per-class accuracy = {min_class_acc:.4f} > 0.60")

        assert history['loss_history'][-1] < history['loss_history'][0], \
            'Train loss did not decrease'
        print('  PASS  Training loss decreased')

        assert history['val_acc_history'][-1] > history['val_acc_history'][0], \
            'Validation accuracy did not improve'
        print('  PASS  Validation accuracy improved')

        print('\n  ALL CHECKS PASSED — exit 0')

    except AssertionError as e:
        print(f'\n  FAIL: {e}')
        exit_code = 1

    outputs = {
        **history,
        'val_accuracy':      val_m['accuracy'],
        'val_loss':          val_m['loss'],
        'val_mse':           val_m['mse'],
        'val_r2':            val_m['r2'],
        'confusion_matrix':  val_m['confusion_matrix'],
        'per_class_acc':     val_m['per_class_acc'],
    }
    save_artifacts(outputs, cfg)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

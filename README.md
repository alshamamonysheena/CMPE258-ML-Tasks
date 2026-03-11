# CMPE 258 — Deep Learning: Four New PyTorch ML Tasks

**Course:** CMPE 258 — Deep Learning  
**Assignment:** Apply Deep Learning Training and Evaluation to Four New Tasks  
**Reference Protocol:** [CoderGym MLtasks (pytorch_task_v1)](https://github.com/lkk688/CoderGym/blob/main/MLtasks/ml_tasks.json)

---

## Overview

This repository contains **four new machine learning tasks** implemented in pure PyTorch, following the `pytorch_task_v1` interface protocol defined in the CoderGym MLtasks framework. Each task introduces either a new dataset, a new algorithm variant, or a new training feature not present in the original 68-task registry.

Every task is a **self-contained, self-verifiable** Python script (`task.py`) that:
- Trains a model end-to-end
- Evaluates on both train and validation splits
- Reports standard metrics (MSE, R2) plus task-specific metrics
- Asserts quality thresholds and exits with `sys.exit(0)` on success or `sys.exit(1)` on failure

---

## Repository Structure

```
MLtasks/
└── tasks/
    ├── rnn_lvl5_timeseries_forecast/   Task 1 — LSTM Time-Series Forecasting
    │   ├── task.py
    │   └── outputs/                    (generated on first run)
    ├── linreg_lvl5_lasso_l1/           Task 2 — LASSO (L1) Regression
    │   ├── task.py
    │   └── outputs/
    ├── cnn_lvl5_fashionmnist/          Task 3 — CNN on FashionMNIST
    │   ├── task.py
    │   └── outputs/
    └── mlp_lvl5_label_smoothing/       Task 4 — MLP with Label Smoothing
        ├── task.py
        └── outputs/
```

---

## Tasks

### Task 1 — LSTM Univariate Time-Series Forecasting
**ID:** `rnn_lvl5_timeseries_forecast`  
**Series:** Sequence Models (RNN/LSTM) — Level 5  
**New Element:** New dataset type (time-series forecasting). The existing RNN series covers character-level generation, sentiment classification, seq2seq, and packed sequences — none of which perform time-series regression forecasting.

**What it does:**
- Generates a synthetic noisy sine-wave time series
- Uses a sliding window of 30 past values to predict the next value
- Trains a 2-layer LSTM with gradient clipping
- Evaluates with MSE, RMSE, R2, MAE

**Quality thresholds:** Val R² > 0.85, Val MSE < 0.05, training loss decreases  
**Result:** Val R² = 0.9943, Val MSE = 0.0028 ✅

---

### Task 2 — LASSO (L1) Regression vs Ridge (L2) Comparison
**ID:** `linreg_lvl5_lasso_l1`  
**Series:** Linear Regression — Level 5  
**New Element:** L1 (LASSO) regularization. The existing `linreg_lvl3` covers Ridge (L2) only. This task introduces LASSO and demonstrates its sparsity-inducing property on a feature-selection dataset.

**What it does:**
- Generates a dataset with 20 features, only 4 of which are truly informative (the rest are noise)
- Trains a linear model with L1 (LASSO) penalty using Adam optimizer
- Trains a second model with L2 (Ridge) penalty as a baseline
- Compares L1 norms and sparsity ratios — LASSO zeroes out the 16 noise features

**Quality thresholds:** Val R² > 0.90, LASSO L1-norm ≤ Ridge L1-norm, LASSO sparsity > 50%  
**Result:** Val R² = 0.9927, LASSO sparsity = 80% (noise features zeroed out) ✅

---

### Task 3 — CNN Classifier on FashionMNIST
**ID:** `cnn_lvl5_fashionmnist`  
**Series:** Convolutional Neural Networks — Level 5  
**New Element:** New dataset (FashionMNIST). The existing `cnn_lvl2_lenet_mnist` covers MNIST; FashionMNIST is a harder 10-class clothing dataset with higher inter-class visual similarity.

**What it does:**
- Downloads FashionMNIST (60,000 training images, 10 classes of clothing)
- Trains a CNN with Batch Normalization, data augmentation (random crop, horizontal flip), and a StepLR scheduler
- Reports per-class accuracy and a full 10×10 confusion matrix
- Evaluates with loss, accuracy, MSE, R2

**Architecture:** Conv→BN→ReLU→Pool (×2) → FC→BN→ReLU→Dropout→FC  
**Quality thresholds:** Val accuracy > 0.85, min per-class accuracy > 0.60  
**Result:** Val accuracy = 93.4%, min per-class = 81.7% (Shirt) ✅

---

### Task 4 — MLP with Label Smoothing Regularization
**ID:** `mlp_lvl5_label_smoothing`  
**Series:** Neural Networks (MLP) — Level 5  
**New Element:** Label smoothing as a training feature. The existing MLP series (levels 1–4) covers manual backprop, autograd modules, LR schedulers/AMP/checkpointing, and hyperparameter search — none uses label smoothing.

**What it does:**
- Generates a synthetic 5-class classification dataset (2000 samples, 20 features)
- Trains an MLP with label smoothing (ε = 0.1) using a custom `LabelSmoothingCrossEntropy` loss
- Trains an identical baseline without smoothing for comparison
- Demonstrates that label smoothing reduces over-confidence (lower mean max-class probability)
- Evaluates with loss, accuracy, MSE, R2, macro-F1, mean confidence

**Quality thresholds:** Val accuracy > 0.70, macro-F1 > 0.70, LS confidence < baseline confidence  
**Result:** Val accuracy = 96.3%, macro-F1 = 0.9617, LS confidence 86.7% vs baseline 95.8% ✅

---

## Running the Tasks

### Prerequisites

```bash
# Activate a Python environment with the required packages
pip install torch torchvision numpy scikit-learn matplotlib
```

### Run Any Task

```bash
# Navigate to the task folder and run
cd tasks/rnn_lvl5_timeseries_forecast
python3 task.py
echo "Exit code: $?"   # 0 = PASS, 1 = FAIL

cd tasks/linreg_lvl5_lasso_l1
python3 task.py
echo "Exit code: $?"

cd tasks/cnn_lvl5_fashionmnist
python3 task.py        # Note: downloads ~30MB FashionMNIST on first run
echo "Exit code: $?"

cd tasks/mlp_lvl5_label_smoothing
python3 task.py
echo "Exit code: $?"
```

### Expected Output (each task)

Each script prints training progress, train/val metrics, quality threshold checks, and ends with:
```
ALL CHECKS PASSED — exit 0
Artifacts saved to .../outputs/
```

Output plots and a `metrics.json` are saved to `tasks/<task_id>/outputs/`.

---

## Protocol Compliance

All tasks implement the required `pytorch_task_v1` interface functions:

| Function | Description |
|---|---|
| `get_task_metadata()` | Returns task ID, series, level, algorithm description |
| `set_seed(seed)` | Sets `torch` and `numpy` seeds for reproducibility |
| `get_device()` | Returns CUDA device if available, else CPU |
| `make_dataloaders(cfg)` | Returns train and validation `DataLoader` objects |
| `build_model(cfg)` | Constructs and returns the PyTorch model |
| `train(model, loaders, cfg)` | Trains the model, returns loss history |
| `evaluate(model, loader, cfg)` | Returns MSE, R2, and task-specific metrics |
| `predict(model, x, cfg)` | Runs inference on new input |
| `save_artifacts(outputs, cfg)` | Saves plots and metrics JSON to `outputs/` |

The `if __name__ == '__main__':` block in each file trains the model, evaluates on both splits, asserts quality thresholds, and calls `sys.exit(exit_code)` — making each script its own test.

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Model definition, training, tensors |
| `torchvision` | FashionMNIST dataset (Task 3 only) |
| `numpy` | Numerical operations |
| `scikit-learn` | Synthetic dataset generation (Task 4) |
| `matplotlib` | Saving training curve and evaluation plots |

# Tuning Notes — Model A Sweeps (Role 5)

Fixed setup: `configs/exp_custom_cnn.yaml` (`CustomCNN`, 406,369 params), 5 equal epochs (no early stopping), seed 42, validation split only (`val_ds`, `n = 5,477`; held-out test set untouched).

- **Lowest single-epoch validation loss:** Adam, `lr = 1e-4`, `batch_size = 16` (`best_val_loss = 0.6359` at epoch 4, though unstable at epoch 5).
- **Most stable overall configuration:** Adam, `lr = 1e-4`, `batch_size = 32` (`val_acc = 0.6215`, `val_auc = 0.6486`, `val_loss = 0.6543`) or `batch_size = 64` (`val_acc = 0.6171`, `val_auc = 0.6473`, `val_recall = 0.5734`).

## Per-run diagnosis

| run | factor | value | verdict | evidence |
|---|---|---|---|---|
| `tune_opt_sgd` | optimizer | `sgd` (`lr=0.01`) | **UNDER-TRAINED / STABLE** | smooth convergence through epoch 4 (`best_val_loss=0.6441`, final `val_acc=0.6148`, `val_auc=0.6290`) |
| `tune_opt_sgd_mom` | optimizer | `sgd_momentum` (`lr=0.01`) | **UNDER-TRAINED / STABLE** | slightly better recall & AUC than plain SGD (`best_val_loss=0.6445`, final `val_acc=0.6155`, `val_auc=0.6390`) |
| `tune_opt_adam` | optimizer | `adam` (`lr=1e-3`) | **UNSTABLE / COLLAPSED** | `val_loss` spiked above `1.05` at epoch 4 (`final=0.8095`) and `val_recall` collapsed to `0.0041` |
| `tune_lr_1e-4` | learning_rate (Adam) | `1e-4` | **STILL IMPROVING (BEST STABILITY)** | `val_loss` decreased smoothly to epoch 5 (`0.692 -> 0.654`), highest final `val_acc=0.6215` & `val_auc=0.6486` |
| `tune_opt_adam` | learning_rate (Adam) | `1e-3` | **UNSTABLE / COLLAPSED** | too high for from-scratch CustomCNN with BatchNorm (`val_loss` spiked at epoch 4) |
| `tune_lr_1e-2` | learning_rate (Adam) | `1e-2` | **UNDERFITTING (LR TOO HIGH)** | `train_loss` barely moved (`0.678 -> 0.675`) and `val_acc` stayed at `0.5890` (near majority floor) |
| `tune_bs_16` | batch_size (Adam, `1e-4`) | `16` | **NOISY / OVER-SENSITIVE** | best single epoch at epoch 4 (`val_loss=0.6359`), then spiked to `0.7618` at epoch 5 (`val_recall=0.0459`) |
| `tune_lr_1e-4` | batch_size (Adam, `1e-4`) | `32` | **STILL IMPROVING (BEST STABILITY)** | smooth decrease through epoch 5 (`val_loss=0.6543`, `val_acc=0.6215`, `val_auc=0.6486`) |
| `tune_bs_64` | batch_size (Adam, `1e-4`) | `64` | **STABLE / BALANCED** | steady convergence (`best_val_loss=0.6468`, final `val_acc=0.6171`, highest final `val_recall=0.5734`) |

## Key Takeaways

1. **Optimizer:** On from-scratch Model A, `sgd_momentum` (`0.6390` AUC) and `sgd` (`0.6290` AUC) were far more stable than Adam at `lr=1e-3`, which spiked in `val_loss` at epoch 4.
2. **Learning Rate (Adam):** Lowering Adam's LR from `1e-3` to `1e-4` eliminated the spike and produced the best overall stability (`val_acc=0.6215`, `val_auc=0.6486`), while `1e-2` failed to learn.
3. **Batch Size (Adam, `1e-4`):** `batch_size=16` had noisy BatchNorm statistics (spiking at epoch 5), whereas `batch_size=32` and `64` remained smooth — supporting keeping **`batch_size=32` + low-LR Adam** in our final Model C config (`configs/exp_final.yaml`).

Curves: `experiments/curves_tune_*.png` (one per run) and `experiments/tuning_comparison.png`.

## Caveats

- Training loss/accuracy are measured *during* the epoch with augmentation and dropout active, and training loss is class-weighted; a small train–val gap is expected.
- Runs are capped at 5 epochs on a from-scratch CNN (`CustomCNN`), so runs still decreasing in `val_loss` at epoch 5 are under-trained rather than converged.
- Single seed (`42`) per setting: small differences (< 0.01 in `val_loss`) should be interpreted cautiously.

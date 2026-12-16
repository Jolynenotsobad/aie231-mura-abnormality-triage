# Phase 4 Ablation Studies (Role 2 — Data Engineer)

## 1. Equal-Epoch Model C Ablations (Augmentation & Class Weights)

All three runs use the fixed config `configs/exp_ablation_model_c.yaml` (`resnet50_finetune`, `epochs=5` with no early stopping so every run completes the exact same 5 epochs, `batch_size=32`, `adam`, `lr=1e-5`, `dropout_rate=0.3`, `seed=42`). Evaluated on the patient-grouped validation split (`val_ds`, `n = 5,477` images; test set untouched).

| Run ID | Augmentation | Class Weights | Train Acc | Val Acc | Normal Recall | Abnormal Recall | Macro-F1 | Cohen's κ | ROC-AUC | Val Loss |
|---|---|---|---|---|---|---|---|---|---|---|
| `model_c_ablation_base` | `true` | `true` | 0.8034 | 0.7668 | 0.7978 | **0.7214** | **0.7589** | **0.5178** | **0.8329** | 0.5144 |
| `model_c_ablation_no_aug` | `false` | `true` | 0.9058 | 0.7526 | 0.7699 | 0.7273 | 0.7459 | 0.4921 | 0.8251 | 0.6700 |
| `model_c_ablation_no_cw` | `true` | `false` | 0.8096 | **0.7738** | **0.8762** | 0.6238 | 0.7563 | 0.5159 | 0.8306 | **0.5128** |

### Key Findings

1. **Augmentation Ablation (`model_c_ablation_base` vs `model_c_ablation_no_aug`):**
   - Disabling augmentation causes severe overfitting: training accuracy climbs to `0.9058` while validation accuracy drops to `0.7526` (a **15.32 pp** train–val gap vs **3.66 pp** with augmentation), and `val_loss` spikes from `0.5144` to `0.6700`.
   - With augmentation enabled, Cohen's κ improves from `0.4921` to `0.5178` (+0.0257), Macro-F1 rises from `0.7459` to `0.7589`, and ROC-AUC increases from `0.8251` to `0.8329`.
   - **Takeaway:** Training-only spatial augmentation (flip, rotation, shift, zoom) is essential to prevent memorization and improve generalization on MURA radiographs.

2. **Class-Weight Ablation (`model_c_ablation_base` vs `model_c_ablation_no_cw`):**
   - Disabling balanced class weights biases predictions toward the majority Normal class: Normal recall increases from `0.7978` to `0.8762` (+7.84 pp), slightly raising raw accuracy (`0.7668` → `0.7738`), **but Abnormal recall drops sharply from `0.7214` to `0.6238` (-9.76 pp)**.
   - Balanced class weights achieve the highest Macro-F1 (`0.7589`), Cohen's κ (`0.5178`), and ROC-AUC (`0.8329`).
   - **Takeaway:** In clinical triage, missed abnormalities (false negatives) are far costlier than false positives; keeping training-only balanced class weights is critical for high abnormal sensitivity.

---

## 2. Earlier Model A Class-Weight Ablation (Which Epoch Each Number Comes From)

Both runs use `configs/exp_ablation_cw.yaml` / `configs/exp_ablation_no_cw.yaml`
(same seed 42, same hyperparameters; only `use_class_weights` differs).
Early stopping monitors `val_loss` with `restore_best_weights: true`.

| Run | Epochs run | Best epoch (lowest val_loss) | Weights evaluated in `class_weight_ablation.csv` |
|---|---|---|---|
| with class weights | 4 | 1 (0.6574) | epoch 1 |
| without class weights | 5 | 3 (0.6569) | epoch 3 |

- `class_weight_ablation.csv`: validation metrics (threshold 0.5) of the **restored best weights**.
- `log.csv` (`val_loss`, `val_metric` columns): values of the **last epoch** that ran
  (epoch 4 for the weighted run, epoch 5 for the unweighted run).
  This is why `val_metric` there (0.6034 / 0.5941) differs from the accuracy in the ablation file (0.606 / 0.6138).

Caveat: the two models were trained for different lengths, validation recall swings between
0.00 and 0.43 from epoch to epoch, and a single seed was used. The difference between the two
runs should not be read as a confirmed effect of class weights.

## How `class_weight_ablation.csv` was produced

After both runs finish (`python -m src.train --config configs/exp_ablation_cw.yaml`, then the `no_cw` config), the metrics were computed on the validation split only (never the test set):

```python
import numpy as np, pandas as pd, tensorflow as tf
from src.data import get_datasets, load_config
from src.evaluate import compute_metrics

cfg = load_config("configs/exp_ablation_cw.yaml")
val_ds = get_datasets(config=cfg, build_tf=True)["val_ds"]   # not shuffled, so the order is fixed
y_val = np.concatenate([y.numpy() for _, y in val_ds]).astype(int)

rows = []
for name, path in [("no_class_weights", "models/model_a_no_cw.keras"),
                   ("with_class_weights", "models/model_a_cw.keras")]:
    model = tf.keras.models.load_model(path, compile=False)
    probs = model.predict(val_ds, verbose=0).ravel()
    m = compute_metrics(y_val, (probs >= 0.5).astype(int), y_prob=probs)
    m["model"] = name
    rows.append(m)

df = pd.DataFrame(rows).set_index("model")[
    ["accuracy", "normal_recall", "recall", "macro_f1", "kappa", "auc"]].round(4)
df.to_csv("experiments/class_weight_ablation.csv")
```

The augmentation settings in both configs (flip, rotation, shift, zoom) are all used by `src/data.py`; the two runs differ only in `use_class_weights`.

# Model A class-weight ablation: which epoch each number comes from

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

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

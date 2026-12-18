# Final Model Freeze & 3-Seed Validation Results (Phase 4 — Stage 2)

**Owner:** Role 1 — Tech Lead (`@Jolynenotsobad`)  
**Frozen Config:** `configs/exp_final.yaml`  
**Validation Split Only:** `val_ds` (`n = 5,477` images, `2,023` studies; `split.random_seed = 42` held constant across all 3 seeds). **The held-out test set (`n = 5,554`) was NOT touched.**

---

## 1. Why This Configuration Was Frozen (Stage 1 Evidence)

| Component | Frozen Choice | Supporting Stage 1 Evidence |
|---|---|---|
| **Architecture** | Model C (`resnet50_finetune`, `conv5` unfrozen, BN frozen) | Outperforms Model A ($\kappa = 0.193$) and frozen Model B ($\kappa = 0.448$) by $+0.070$ $\kappa$ and $+14.0$ pp abnormal recall (PR #15) |
| **Classifier Head** | `Dense(256, relu)` + `Dropout(0.3)` | Best abnormal recall (`0.581`) without doubling head params (`512`) or overfitting at epoch 5 (`dropout=0.0`) (Role 4, PR #15) |
| **Data Augmentation** | Enabled (flip, rotation $20^\circ$, shift $0.1$, zoom $0.1$, train-only) | Disabling augmentation caused a 15.3 pp train–val gap and dropped $\kappa$ from `0.5178` to `0.4921` (Role 2, PR #14) |
| **Imbalance Handling** | Balanced training-only class weights ON | Disabling class weights dropped abnormal recall by $-9.76$ pp (`0.7214` $\to$ `0.6238`) and lowered Macro-F1, $\kappa$, and AUC (Role 2, PR #14) |
| **Optimization** | Adam (`lr = 1e-5`), `batch_size = 32`, `epochs = 5`, `EarlyStopping(val_loss, patience=3, restore_best_weights=true)` | Role 5 (PR #21) confirmed low-LR Adam + `batch_size=32` avoids `batch_size=16` BatchNorm spikes and high-LR collapse |
| **Decision Threshold** | **`0.45`** (team-agreed triage threshold) | Raises abnormal sensitivity while keeping $\kappa$ within $0.02$ of optimal (Role 6, PR #13) |

---

## 2. 3-Seed Validation Stability (`experiments/final_3seed_summary.csv`)

### At Default Threshold `0.50` (Matches `experiments/eval/val_results.csv`)

| Run ID | Seed | Accuracy | Normal Recall | Precision | Abnormal Recall | Macro-F1 | Cohen's $\kappa$ | ROC-AUC | Study $\kappa$ | Study Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `final_seed42` | 42 | 0.7749 | 0.8218 | 0.7301 | 0.7061 | 0.7653 | 0.5307 | 0.8361 | 0.5937 | 0.7181 |
| `final_seed123` | 123 | 0.7793 | 0.8863 | 0.7889 | 0.6224 | 0.7613 | 0.5264 | 0.8401 | 0.5910 | 0.6505 |
| `final_seed2025` | 2025 | **0.7853** | 0.8762 | 0.7824 | 0.6521 | **0.7702** | **0.5426** | 0.8380 | **0.6030** | 0.6709 |
| **Mean ± Std** | — | **0.7798 ± 0.0052** | **0.8614 ± 0.0347** | **0.7671 ± 0.0322** | **0.6602 ± 0.0424** | **0.7656 ± 0.0045** | **0.5332 ± 0.0084** | **0.8381 ± 0.0020** | **0.5959 ± 0.0063** | **0.6798 ± 0.0347** |

### At Agreed Triage Threshold `0.45`

| Run ID | Seed | Accuracy | Normal Recall | Precision | Abnormal Recall | Macro-F1 | Cohen's $\kappa$ | ROC-AUC | Study $\kappa$ | Study Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `final_seed42` | 42 | 0.7663 | 0.7911 | 0.7046 | 0.7300 | 0.7590 | 0.5181 | 0.8361 | 0.5567 | 0.7474 |
| `final_seed123` | 123 | 0.7782 | 0.8642 | 0.7663 | 0.6521 | 0.7635 | 0.5288 | 0.8401 | 0.5878 | 0.6735 |
| `final_seed2025` | 2025 | **0.7818** | 0.8510 | 0.7571 | 0.6805 | **0.7697** | **0.5401** | 0.8380 | **0.5956** | 0.7054 |
| **Mean ± Std** | — | **0.7754 ± 0.0081** | **0.8354 ± 0.0390** | **0.7427 ± 0.0333** | **0.6875 ± 0.0394** | **0.7641 ± 0.0054** | **0.5290 ± 0.0110** | **0.8381 ± 0.0020** | **0.5800 ± 0.0206** | **0.7088 ± 0.0371** |

- **Selected final checkpoint:** **`final_seed2025`** (`models/final_model.keras`) — highest validation $\kappa$ (`0.5401` at `0.45`, `0.5426` at `0.50`) and study-level $\kappa$ (`0.5956` at `0.45`, `0.6030` at `0.50`).
- **Low seed variance:** ROC-AUC std is only `0.0020` and Macro-F1 std is `0.0045`–`0.0054`, confirming reliable convergence across random seeds.

---

## 3. Handoff to Role 6 — Single Locked Test-Set Evaluation (Stage 2 Step 3)

Once this PR is merged and `models/final_model.keras` (`final_seed2025`) is shared, Role 6 unlocks the held-out test split **once**:

```bash
# 1. Final frozen model on held-out test split at agreed threshold 0.45
python -m src.evaluate --config configs/exp_final.yaml --model models/final_model.keras --name final_model --split test --threshold 0.45

# 2. Checkpoint 2 baselines on held-out test split
python -m src.evaluate --config configs/exp_baseline.yaml --baselines --split test

# 3. Re-measure inference latency and saved model size on models/final_model.keras
python -m src.measure_inference --model models/final_model.keras --image <sample_xray.png> --out experiments/inference.json
```

Then inspect `experiments/eval_test/final_model/worst_predictions.csv` + `.png` ($\ge 20$ misclassified test radiographs), update `notebooks/02_results.ipynb`, and finalize `report/report.pdf`.

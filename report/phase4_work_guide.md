# Phase 4 Team Work Guide (Checkpoint 4 — End of Week 13)

**Goal:** Finish all tuning and ablations, pick our best model, run the final test-set evaluation, build the demo app, and draft the report.

## 3 Rules Everyone Must Follow
1. **Never touch the test set** until Stage 2 says "freeze." All tuning, ablations, and threshold choices use **train + validation only**.
2. **Change one thing at a time** from a fixed starting config, and give every run a **unique `--run-id`** and **`save_path`** so nothing gets overwritten.
3. **Use Google Colab (T4 GPU)** for training runs, then commit your updated `experiments/log.csv`, `experiments/history/*.csv`, `experiments/curves_*.png`, and notes via a Pull Request.

---

## Stage 1 — Setup & Run Experiments (In Parallel)

### Quick Prep First (Tech Lead — `@Jolynenotsobad`)
- Merge **PR #7** (Ahmed's fixed `src/logger.py`) once GitHub CI is green. *(Done)*
- Expose Phase 4 CLI/config flags (`--dropout`, `--activation`, `--dense-units`, `--filters`, `--no-augment`, `--save-path` in `src.train`, plus `--split test`, `evaluate_by_body_part`, and `sweep_thresholds` in `src.evaluate`). *(Ready in Tech Lead prep PR)*

### Who Runs What (On Train + Val Only)

- **Ahmed Abdelaziz (Role 5 — Experimentation)**
  - Run **3 optimizers** (`sgd`, `sgd_momentum`, `adam`), **3 learning rates** (`1e-4`, `1e-3`, `1e-2`), and **3 batch sizes** (`16`, `32`, `64`) on real MURA data from one fixed config (e.g., `configs/exp_custom_cnn.yaml`, 5 epochs, `seed=42`).
  - Example commands:
    ```bash
    python -m src.train --config configs/exp_custom_cnn.yaml --optimizer sgd --lr 0.01 --run-id tune_opt_sgd --author "Ahmed Abdelaziz"
    python -m src.train --config configs/exp_custom_cnn.yaml --optimizer sgd_momentum --lr 0.01 --run-id tune_opt_sgd_mom --author "Ahmed Abdelaziz"
    python -m src.train --config configs/exp_custom_cnn.yaml --optimizer adam --lr 0.001 --run-id tune_opt_adam --author "Ahmed Abdelaziz"
    ```
    *(Then keep Adam and swap `--lr`, then keep best LR and swap `--batch-size`.)*
  - Write a short note explaining whether the curves in `experiments/curves_*.png` show overfitting or underfitting.

- **Ziad (Role 2 — Data Engineer)**
  - **Augmentation ablation:** Run the exact same config with `augmentation.enabled: true` vs `false`.
  - **Class-weight ablation:** Re-run `exp_ablation_cw.yaml` vs `exp_ablation_no_cw.yaml` with the same number of epochs (or on Model C) so the comparison is completely fair, and update `experiments/ablation_notes.md`.

- **Youssef Elserafy (Role 4 — Model Architect)**
  - **Architecture study:** Test 2–3 head/layer sizes (e.g., `dense_units`: `64` vs `256` vs `512` on ResNet-50).
  - **Dropout ablation:** `dropout_rate: 0.0` vs `0.5` (or `0.3`).
  - **Activation ablation:** `relu` vs `tanh` vs `sigmoid`.
  - **Transfer learning ablation:** Keep the matched Model B (frozen) vs Model C (fine-tuned) comparison updated in `report/models_b_c.md`.

- **Abdelrahman Wael (Role 3 — Baseline & Analysis)** *(or shared with Tech Lead)*
  - Train Model A for 10–15 epochs on Colab GPU to see how well a from-scratch CNN performs when not undertrained.
  - Break down validation scores by the 7 MURA body parts (`XR_ELBOW` through `XR_WRIST`).

---

## Stage 2 — Pick the Winner & Run Final Test (Freeze Results)

1. **Tune the decision threshold on validation (Abdelrahman Mohamed — Role 6)**
   - Model C currently has `0.651` abnormal recall at threshold `0.5`. Test lower thresholds (e.g., `0.35`, `0.40`, `0.45`) on `val_ds` only to find the best clinical trade-off between Cohen's $\kappa$ and catching abnormal X-rays.

2. **Freeze final config & run 3 seeds (Tech Lead — Role 1)**
   - Lock the winning settings in `configs/exp_final.yaml` and train with 3 seeds:
     ```bash
     python -m src.train --config configs/exp_final.yaml --seed 42   --run-id final_seed42   --author "Tech Lead"
     python -m src.train --config configs/exp_final.yaml --seed 123  --run-id final_seed123  --author "Tech Lead"
     python -m src.train --config configs/exp_final.yaml --seed 2025 --run-id final_seed2025 --author "Tech Lead"
     ```
   - Compute **mean ± std** across the 3 seeds for the final results table.

3. **Unlock the test set ONCE & analyze errors (Abdelrahman Mohamed — Role 6)**
   - Run `src.evaluate --split test` on the final model + baselines (`Majority`, `Logistic`, Models A, B, C/Final) to get final test accuracy, per-class P/R/F1, macro-F1, $\kappa$, confusion matrix, ROC/AUC, and study-level $\kappa$.
   - Inspect **at least 20 misclassified X-rays** (`worst_predictions.csv/.png`), group them by failure reason (e.g., metal hardware on normal follow-ups, casts/splints, subtle fractures, rotated/dark films), name the #1 mistake pattern, and propose **1 concrete fix**.

---

## Stage 3 — Demo App, Results Notebook & Report

- **Demo App (Abdelrahman Mohamed — Role 6)**
  - Build the Gradio or Streamlit UI in `app/app.py` calling `predict_single()` from `src/predict.py`.
  - Measure and record **inference time per image (ms)** and **model file size on disk (MB)**.
- **Results Notebook (Role 6 + Tech Lead)**
  - Fill in `notebooks/02_results.ipynb` with all final tables, 3-seed `mean ± std`, curves, confusion matrices, ROC plots, and error analysis.
- **Technical Report & Slides (Whole Team)**
  - Draft `report/report.pdf` (**8–10 pages**, IEEE format, sections 1–10 listed in `report/README.md` + team contributions table) and start `report/slides.pdf`.

---

## Done Checklist (Checkpoint 4)
- [ ] PR #7 merged and CI passing
- [ ] Sweeps done on `val` only: ≥ 3 LRs, ≥ 3 batch sizes, ≥ 3 optimizers, ≥ 1 architecture factor
- [ ] ≥ 4 ablations done (augmentation, class weights, dropout, activation, frozen vs fine-tuned)
- [ ] Final model run with ≥ 3 seeds (`mean ± std` reported)
- [ ] Locked test set evaluated once + ≥ 20 misclassified samples analyzed
- [ ] `app/app.py` working + inference speed (ms) and model size (MB) recorded
- [ ] `notebooks/02_results.ipynb` and `report/report.pdf` drafted

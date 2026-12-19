# MURA Abnormality Triage

**Binary classification of musculoskeletal X-ray abnormalities using deep learning.**

> AIE231 — Neural Networks Course Project  
> Alamein International University · Faculty of Computer Science & Engineering  
> **Deliverables:** [Live Public Demo (HF Spaces)](https://huggingface.co/spaces/Jerich-o/mura-abnormality-triage) · [Technical Report (PDF)](report/report.pdf) · [Presentation Slides (PDF)](report/slides.pdf) · [EDA Notebook](notebooks/01_eda.ipynb) · [Results Notebook](notebooks/02_results.ipynb) · [Final Weights (`v1.0` Release)](https://github.com/Jolynenotsobad/aie231-mura-abnormality-triage/releases/tag/v1.0)

---

## Problem Statement

Emergency clinicians and radiologists routinely review large queues of musculoskeletal X-ray studies where delayed recognition of fractures, dislocations, or hardware complications risks permanent functional impairment. This project frames musculoskeletal radiograph triage as a binary image classification task predicting whether a radiograph shows a **Normal (`0`)** or **Abnormal (`1`)** study. Because missed abnormalities (false negatives) delay urgent orthopedic treatment whereas false positives only trigger priority radiologist review, the clinical error cost is strongly asymmetric.

| Aspect | Detail |
|--------|--------|
| **Input** | `(224, 224, 3)` RGB X-ray image rescaled to `[0, 1]` |
| **Output** | $P(\text{Abnormal} \mid x) \in [0, 1]$ via sigmoid |
| **Loss** | Binary cross-entropy with training-only balanced class weights (`0.84` / `1.24`) |
| **Primary metric** | **Cohen's Kappa ($\kappa$)** — chance-corrected agreement under imbalance |
| **Secondary metrics** | **Abnormal Recall (Sensitivity)**, **Macro-F1**, **ROC-AUC** |
| **Operating threshold** | **`0.45`** (selected strictly on validation to raise Abnormal Recall within 0.02 of peak $\kappa$) |

## Dataset Qualification (MURA v1.1)

**MURA v1.1** — Musculoskeletal Radiograph Abnormality Detection (Rajpurkar et al., 2017 · [Stanford ML Group](https://stanfordmlgroup.github.io/competitions/mura/)).

| Criterion | Project Requirement | MURA v1.1 Verification |
|-----------|---------------------|------------------------|
| **Size** | $\ge 5{,}000$ images | **40,005 PNG images** (36,808 train + 3,197 official valid) |
| **Task difficulty** | Binary with clear imbalance | 59.6% Normal / 40.4% Abnormal (image level) across 7 body parts |
| **Real-world mess** | Varying size/quality, imbalance | Mixed `L` (60%) & `RGB` (40%) modes, widths 89–512 px, aspect ratios 0.17–3.88, 4 intra-train byte duplicates |
| **Not a toy** | Non-tutorial dataset | Stanford clinical musculoskeletal radiographs |
| **Licence** | Academic use permitted | Stanford University Research Use Agreement (cited below) |
| **Feasibility** | $< 30$ min/run on Colab GPU | 5-epoch runs fit comfortably under 30 min on Colab T4 |

| Official Split | Studies | Images | Patients | Normal (Images) | Abnormal (Images) |
|----------------|---------|--------|----------|-----------------|-------------------|
| **Train** | 13,457 | 36,808 | 11,184 | 21,935 (59.59%) | 14,873 (40.41%) |
| **Valid (External Benchmark, Unused)** | 1,199 | 3,197 | 783 | 1,667 (52.14%) | 1,530 (47.86%) |

Seven upper-extremity body parts: `XR_ELBOW`, `XR_FINGER`, `XR_FOREARM`, `XR_HAND`, `XR_HUMERUS`, `XR_SHOULDER`, `XR_WRIST`.  
Internal patient-grouped stratified splits on cleaned `train` (`36,804` images after removing 4 byte-identical duplicates): **Train 70% (`25,773`) / Val 15% (`5,477`) / Test 15% (`5,554`, locked until final evaluation)**.

---

## Final Results

### Held-Out Test Split (`n = 5,554` images, Evaluated Once)

| Model | Threshold | Accuracy | Normal Recall | Abnormal Recall | Precision | F1 | Macro-F1 | $\kappa$ | ROC-AUC |
|-------|-----------|----------|---------------|-----------------|-----------|----|----------|----------|---------|
| `MajorityBaseline` | 0.50 | 0.5981 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3743 | 0.0000 | 0.5000 |
| `LogisticBaseline_unweighted` | 0.50 | 0.5835 | 0.8089 | 0.2482 | 0.4659 | 0.3239 | 0.5115 | 0.0618 | 0.5491 |
| `LogisticBaseline_balanced` | 0.50 | 0.5409 | 0.5650 | 0.5049 | 0.4382 | 0.4692 | 0.5323 | 0.0682 | 0.5483 |
| **Model A (`CustomCNN`, 3 epochs)** | 0.50 | 0.6212 | 0.7155 | 0.4807 | 0.5317 | 0.5049 | 0.5991 | 0.1994 | 0.6461 |
| **Model B (`ResNet-50 frozen`, 5 epochs)** | 0.50 | 0.7267 | 0.8718 | 0.5108 | 0.7280 | 0.6003 | 0.6963 | 0.4022 | 0.7780 |
| **Final Model (`ResNet-50 conv5`, seed 2025)** | **0.45** | **0.7825** | **0.8576** | **0.6707** | **0.7599** | **0.7125** | **0.7688** | **0.5387** | **0.8259** |

- **Study-level aggregation (Final Model on test):** Cohen's $\kappa = \mathbf{0.5915}$, Abnormal Recall $= \mathbf{0.6910}$, ROC-AUC $= \mathbf{0.8562}$ (mean-pooling predicted probabilities across views of each study).
- **Inference footprint:** Saved `.keras` size **`210.7 MB`**; median latency **`135 ms / image`** on a Colab T4 GPU (50 runs, including file decoding and preprocessing; see [experiments/inference.json](experiments/inference.json)).
- **Error analysis takeaway:** Across 40 inspected test errors (20 most confident + 20 random), **17 of the 20 most confident false alarms** are normal-labeled studies containing metal orthopedic hardware (plates, screws, wires, or prostheses), whereas random errors are predominantly missed abnormalities on dark/low-contrast or subtle radiographs.

### 3-Seed Validation Summary (`configs/exp_final.yaml`, `n = 5,477`)

| Run / Seed | Threshold | Accuracy | Abnormal Recall | Macro-F1 | $\kappa$ | ROC-AUC | Study $\kappa$ |
|------------|-----------|----------|-----------------|----------|----------|---------|----------------|
| `final_seed42` | 0.45 | 0.7663 | 0.7300 | 0.7590 | 0.5181 | 0.8361 | 0.5567 |
| `final_seed123` | 0.45 | 0.7782 | 0.6521 | 0.7635 | 0.5288 | 0.8401 | 0.5878 |
| **`final_seed2025` (selected)** | **0.45** | **0.7818** | **0.6805** | **0.7697** | **0.5401** | **0.8380** | **0.5956** |
| **Mean $\pm$ Std (3 seeds)** | **0.45** | **0.7754 $\pm$ 0.0081** | **0.6875 $\pm$ 0.0394** | **0.7641 $\pm$ 0.0054** | **0.5290 $\pm$ 0.0110** | **0.8381 $\pm$ 0.0020** | **0.5800 $\pm$ 0.0206** |

> Full hyperparameter sweeps (`experiments/tuning_summary.csv`), ablations (`experiments/ablation_notes.md`), and per-body-part breakdowns (`experiments/body_part_breakdown.csv`) are documented in [report/report.pdf](report/report.pdf) and [notebooks/02_results.ipynb](notebooks/02_results.ipynb).

---

## Bonus Extensions

### 1. Deployed Public Demo (Hugging Face Spaces)
- **Live URL:** [https://huggingface.co/spaces/Jerich-o/mura-abnormality-triage](https://huggingface.co/spaces/Jerich-o/mura-abnormality-triage)
- Runs the quantized **TFLite FP16** (`45.9 MB`) model directly in the browser via TensorFlow.js TFLite WebAssembly (`deploy/hf_space/index.html`, applying the same `224×224` RGB `[0, 1]` preprocessing as `src/predict.py`). Local Gradio inference runs through `src/predict.py` and `app/app.py`.

### 2. Model-Size & Inference-Speed Optimization (`src/optimize_model.py`)
Evaluated on the validation split (`n = 5,477`, `threshold = 0.45`, keeping the internal test split strictly one-shot) with 50 warmed-up single-image timing runs (`experiments/optimization_benchmark.csv`):

| Variant | Size (MB) | Compression | Runtime | Median Latency | Speedup | Cohen's $\kappa$ | Abn. Recall | ROC-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Keras Original` (`final_model.keras`) | 210.72 | 1.0× | GPU (RTX 4060) | 184.8 ms | 1.0× | 0.5405 | 0.6805 | 0.8380 |
| `Keras Infer-Only` (`include_optimizer=False`) | 92.61 | 2.3× | GPU (RTX 4060) | 204.3 ms | 0.9× | 0.5405 | 0.6805 | 0.8380 |
| `TFLite FP32` | 91.66 | 2.3× | CPU (XNNPACK) | **32.3 ms** | **5.7×** | 0.5394 | 0.6800 | 0.8380 |
| **`TFLite FP16` (deployed)** | **45.91** | **4.6×** | CPU (XNNPACK) | **32.9 ms** | **5.6×** | **0.5398** | **0.6782** | **0.8380** |
| `TFLite INT8` (dynamic range) | **23.36** | **9.0×** | CPU (XNNPACK) | 35.8 ms | 5.2× | 0.5373 | 0.6827 | 0.8395 |

### 3. External Benchmark & Second-Dataset Generalization (`src/external_eval.py`)
Frozen `final_model.keras` (`threshold = 0.45`, zero retraining or re-tuning; `experiments/external_eval/external_summary.csv`):

| Dataset | Images | Pos. Rate | Accuracy | Normal Recall | Abn. / Frac. Recall | Macro-F1 | Cohen's $\kappa$ | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MURA Internal Test (reference) | 5,554 | 40.2% | 0.7825 | 0.8576 | 0.6707 | 0.7688 | 0.5387 | 0.8259 |
| **MURA Official Valid** (783 disjoint patients) | 3,197 | 47.9% | **0.7776** | 0.8614 | **0.6863** | 0.7743 | **0.5514** *(study: 0.5869)* | **0.8454** *(study: 0.8617)* |
| **FracAtlas (All)** (3 hospitals, Bangladesh) | 4,083 | 17.6% | 0.6936 | 0.7559 | 0.4019 | 0.5593 | 0.1301 | 0.6275 |
| FracAtlas Upper Limb (`hand` + `shoulder`) | 1,639 | 27.5% | 0.6107 | 0.7040 | 0.3644 | 0.5318 | 0.0654 | 0.5474 |
| FracAtlas Lower Limb (`leg` + `hip`, OOD) | 2,468 | 11.3% | 0.7455 | 0.7817 | 0.4604 | 0.5673 | 0.1598 | 0.6827 |

- The model transfers cleanly to Stanford's untouched **Official MURA Validation** split ($\kappa = 0.5514$, study $\kappa = 0.5869$, AUC $= 0.8454$), while testing on **FracAtlas** (Abedeen et al., *Scientific Data* 2023) quantifies real cross-hospital domain shift (different scanners/JPEG compression + fracture-only labels vs. MURA's all-abnormality labels).

### 4. Unit Tests & Continuous Integration
- **10 pytest modules** in `tests/` (data leakage, models, logger, threshold/app, optimization/TFLite, and external evaluation) run automatically on every push and PR via `.github/workflows/tests.yml`.

---

## Repository Structure

```
aie231-mura-abnormality-triage/
├── README.md
├── requirements.txt                 # Pinned package versions
├── pytest.ini
├── .github/workflows/tests.yml      # GitHub Actions CI running pytest
├── configs/
│   ├── base.yaml                    # Shared paths, split, and image preprocessing
│   ├── exp_baseline.yaml            # Majority & logistic regression baselines
│   ├── exp_custom_cnn.yaml          # Model A (Custom CNN from scratch)
│   ├── exp_resnet50_frozen.yaml     # Model B (Frozen ResNet-50 + head)
│   ├── exp_resnet50_finetune.yaml   # Model C (ResNet-50 conv5 fine-tuned)
│   ├── exp_ablation_*.yaml          # Augmentation and class-weight ablation configs
│   └── exp_final.yaml               # Frozen final configuration (seed 2025, thr 0.45)
├── data/
│   ├── download_mura.py             # Download & integrity verification
│   └── README.md
├── notebooks/
│   ├── 01_eda.ipynb                 # Executed EDA + baseline benchmark
│   ├── 02_results.ipynb             # Complete validation, test & error analysis
│   └── colab_role*.ipynb            # Reproducible Colab runners for sweeps/ablations
├── src/
│   ├── data.py                      # Leak-free patient splitting, cleaning, tf.data
│   ├── models.py                    # Baselines, Model A, Models B & C (ResNet-50)
│   ├── train.py                     # Unified CLI training & experiment runner
│   ├── logger.py                    # Unified CSV experiment logging & learning curves
│   ├── param_count.py               # Hand parameter-count formulas vs Keras summary()
│   ├── gradient_tape_step.py        # Manual tf.GradientTape training step verification
│   ├── evaluate.py                  # Metrics, confusion matrix, ROC, study & test eval
│   ├── body_part_analysis.py        # Per-body-part validation breakdown & plots
│   ├── tune_threshold.py            # Validation operating-threshold sweep (0.45 rule)
│   ├── predict.py                   # Single-image inference (shared preprocessing)
│   └── measure_inference.py         # Model size & median latency benchmark
├── tests/                           # 9 pytest modules (leakage, models, hooks, app)
├── experiments/
│   ├── log.csv                      # Master neural-network experiment log
│   ├── final_3seed_summary.csv      # 3-seed validation table (mean ± std)
│   ├── tuning_summary.csv           # Role 5 optimizer / LR / batch-size sweeps
│   ├── eval/                        # Validation metrics, plots, and probabilities
│   ├── eval_test/                   # Locked held-out test results & 40-image error grids
│   ├── history/                     # Per-epoch Keras training histories
│   └── inference.json               # Measured latency & disk size
├── models/                          # Place downloaded final_model.keras here (gitignored)
├── app/
│   └── app.py                       # Live Gradio triage demo
└── report/
    ├── report.pdf                   # 8-page IEEE conference technical report
    ├── slides.pdf                   # 13-slide final presentation deck
    ├── demo_screenshot.png          # Live Gradio demo screenshot
    └── models_b_c.md                # Full layer-by-layer hand parameter count tables
```

---

## Setup & Reproduction

### 1. Install dependencies & verify dataset

```bash
git clone https://github.com/Jolynenotsobad/aie231-mura-abnormality-triage.git
cd aie231-mura-abnormality-triage
pip install -r requirements.txt
```

Extract `MURA-v1.1` under `data/MURA-v1.1` (or set `MURA_DATA_DIR`), then verify integrity and run the unit test suite:

```bash
python data/download_mura.py --verify --data-root data/MURA-v1.1
pytest -v tests/
```

### 2. Reproduce the final model & held-out test metrics

Train the frozen final configuration (`seed=2025`) and evaluate once on the held-out test split at threshold `0.45`:

```bash
python -m src.train --config configs/exp_final.yaml --seed 2025 --run-id final_seed2025 --save-path models/final_model.keras
python -m src.evaluate --config configs/exp_final.yaml --model models/final_model.keras --name final_model --split test --threshold 0.45
```

*(Alternatively, download the pre-trained `final_model.keras` (`210.7 MB`) directly from the [GitHub `v1.0` Release](https://github.com/Jolynenotsobad/aie231-mura-abnormality-triage/releases/tag/v1.0) into `models/final_model.keras` and run the `src.evaluate` command above.)*

### 3. Reproduce baselines, hand parameter counts & `GradientTape` check

```bash
python -m src.evaluate --config configs/exp_baseline.yaml --baselines --split test
python -m src.param_count --model b
python -m src.gradient_tape_step --config configs/exp_resnet50_frozen.yaml --steps 15
```

### 4. Single-image inference & live Gradio demo

```bash
# Single X-ray prediction via CLI
python -m src.predict --image path/to/xray.png --model models/final_model.keras --threshold 0.45

# Launch the interactive Gradio demo (default threshold = 0.45)
python app/app.py --model models/final_model.keras --threshold 0.45
```

---

## Team & Roles

| Role | Member | Work Package |
|------|--------|--------------|
| 1. Tech Lead | Abdelrahman Bassem (`@Jolynenotsobad`) | Problem formulation, repository structure, configs, `src/train.py`, PR reviews & merges, final 3-seed training (`exp_final.yaml`) |
| 2. Data Engineer | Ziad Khaled (`@xZiadBozu`) | `src/data.py`, leak-free patient splits, augmentation & class-weight ablations |
| 3. Baseline & Analysis Engineer | Abdelrahman Wael (`@abdelrhmanwael000`) | EDA notebook (`01_eda.ipynb`), baselines, Model A (`CustomCNN`) & body-part analysis |
| 4. Model Architect | Youssef Elserafy (`@elserafyyousef4-tech`) | Models B & C (`src/models.py`), `src/param_count.py`, `src/gradient_tape_step.py`, head/dropout/activation ablations |
| 5. Experimentation Engineer | Ahmed Abdelaziz (`@ahmedhendy7`) | `src/logger.py`, learning-curve plots, optimizer / learning-rate / batch-size sweeps |
| 6. Evaluation & Deployment Engineer | Abdelrahman Mohamed (`@abdelrahman77mohammad-ops`) | `src/evaluate.py`, `src/predict.py`, threshold tuning, test evaluation, 40-image error analysis, Gradio demo, report & slides |

---

## Citation & Ethics

```bibtex
@article{rajpurkar2017mura,
  title={MURA: Large Dataset for Abnormality Detection in Musculoskeletal Radiographs},
  author={Rajpurkar, Pranav and Irvin, Jeremy and Bagul, Aarti and others},
  journal={arXiv preprint arXiv:1712.06957},
  year={2017}
}
```

This model is a **course project (AIE231)** and is **not a clinical diagnostic tool**.

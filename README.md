# MURA Abnormality Triage

**Binary classification of musculoskeletal X-ray abnormalities using deep learning.**

> AIE231 — Neural Networks Course Project  
> Alamein International University · Faculty of Computer Science & Engineering

---

## Problem Statement

Emergency clinicians and radiologists routinely review large queues of musculoskeletal X-ray studies where delayed recognition of fractures, dislocations, or hardware complications risks permanent functional impairment. This project frames musculoskeletal radiograph triage as a binary image classification task predicting whether a radiograph shows a **Normal (`0`)** or **Abnormal (`1`)** study. Because missed abnormalities (false negatives) delay urgent orthopedic treatment whereas false positives only trigger priority radiologist review, the clinical error cost is strongly asymmetric.

| Aspect | Detail |
|--------|--------|
| **Input** | `(224, 224, 3)` RGB X-ray image rescaled to `[0, 1]` |
| **Output** | $P(\text{Abnormal} \mid x) \in [0, 1]$ via sigmoid |
| **Loss** | Binary cross-entropy with training-only balanced class weights |
| **Primary metric** | **Cohen's Kappa ($\kappa$)** — chance-corrected agreement under imbalance |
| **Secondary metrics** | **Abnormal Recall (Sensitivity)**, **Macro-F1**, **ROC-AUC** |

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
| **Valid (External Benchmark)** | 1,199 | 3,197 | 783 | 1,667 (52.14%) | 1,530 (47.86%) |

Seven upper-extremity body parts: `XR_ELBOW`, `XR_FINGER`, `XR_FOREARM`, `XR_HAND`, `XR_HUMERUS`, `XR_SHOULDER`, `XR_WRIST`.  
Internal patient-grouped stratified splits on cleaned `train` (`36,804` images after removing 4 byte-identical duplicates): **Train 70% (`25,773`) / Val 15% (`5,477`) / Test 15% (`5,554`, locked)**.

## Results — Validation Split (n = 5,477 images, Patient-Grouped)

| Model | Params | Accuracy | Normal Recall | Abnormal Recall | Precision | F1 | Macro-F1 | $\kappa$ | ROC-AUC | Study $\kappa$ |
|-------|--------|----------|---------------|-----------------|-----------|----|----------|----------|---------|--------------|
| `MajorityBaseline` | 0 | 0.5943 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3728 | 0.0000 | 0.5000 | 0.0000 |
| `LogisticBaseline_unweighted` | 4,097 | 0.5759 | 0.8037 | 0.2421 | 0.4571 | 0.3166 | 0.5045 | 0.0495 | 0.5415 | 0.0406 |
| `LogisticBaseline_balanced` | 4,097 | 0.5348 | 0.5558 | 0.5041 | 0.4365 | 0.4678 | 0.5273 | 0.0584 | 0.5412 | 0.0808 |
| **Model A (`CustomCNN`, 3 epochs)** | 406,369 | 0.6171 | 0.7127 | 0.4770 | 0.5313 | 0.5027 | 0.5957 | 0.1929 | 0.6522 | 0.2174 |
| **Model B (`ResNet-50 frozen`, 5 epochs)** | 24.11M | 0.7374 | 0.8750 | 0.5360 | 0.7453 | 0.6236 | 0.7110 | 0.4301 | 0.7893 | 0.4860 |
| **Model C (`ResNet-50 conv5 fine-tuned`, 3 epochs)** | 24.11M | **0.7756** | 0.8608 | **0.6508** | **0.7615** | **0.7018** | **0.7610** | **0.5237** | **0.8263** | **0.5760** |

> - Applying training-only `class_weight='balanced'` on the linear baseline increases Abnormal Recall from **24.21% to 50.41%** (+26.20 pp).
> - Training **Model A (Custom CNN)** from scratch raises Cohen's $\kappa$ from **0.0584 to 0.1929** (study-level $\kappa = 0.2174$) and ROC-AUC from **0.5412 to 0.6522**, confirming spatial convolutions capture radiograph structure beyond pixel-level linear models.
> - ResNet-50 transfer learning further raises Cohen's $\kappa$ to **0.4301** (Model B) and **0.5237** (Model C, study-level $\kappa = 0.5760$).

## Repository Structure

```
aie231-mura-abnormality-triage/
├── README.md
├── requirements.txt
├── pytest.ini
├── configs/
│   ├── base.yaml
│   ├── exp_baseline.yaml
│   ├── exp_custom_cnn.yaml          # Model A (Custom CNN)
│   ├── exp_resnet50_frozen.yaml     # Model B (Frozen ResNet-50)
│   └── exp_resnet50_finetune.yaml   # Model C (Fine-tuned ResNet-50)
├── data/
│   ├── download_mura.py             # Download & integrity verification
│   └── README.md
├── notebooks/
│   ├── 01_eda.ipynb                 # Executed EDA + baseline benchmark
│   └── 02_results.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py                      # Leak-free splitting, cleaning, tf.data
│   ├── models.py                    # Baselines + Models B & C (ResNet-50)
│   ├── train.py                     # One-command training CLI
│   ├── param_count.py               # Hand parameter-count formulas vs Keras summary()
│   ├── gradient_tape_step.py        # Manual tf.GradientTape training step
│   ├── evaluate.py                  # Metrics, confusion matrix, ROC, errors
│   └── predict.py                   # Single-image inference
├── tests/
│   ├── test_pipeline.py
│   └── test_models_bc.py
├── experiments/
│   ├── experiment_log.csv           # Checkpoint 2 baseline log
│   ├── log.csv                      # Milestone 3+ neural network log
│   ├── baseline_results.csv
│   ├── history/                     # Per-epoch Keras training histories
│   ├── gradient_tape/               # GradientTape step loss logs & curve
│   └── *.png                        # Saved EDA & baseline plots
├── models/
├── app/
│   └── app.py
└── report/
    ├── README.md
    └── models_b_c.md                # Architecture choices & hand parameter tables
```

## Setup & Reproduction

```bash
git clone https://github.com/Jolynenotsobad/aie231-mura-abnormality-triage.git
cd aie231-mura-abnormality-triage
pip install -r requirements.txt
```

Verify the local dataset (`MURA-v1.1` extracted under `data/` or set `MURA_DATA_DIR`):

```bash
python data/download_mura.py --verify --data-root data/MURA-v1.1
```

Run unit tests, Checkpoint 2 baselines, and Milestone 3 model training:

```bash
pytest -v tests/
python -m src.train --config configs/exp_baseline.yaml --baseline
python -m src.train --config configs/exp_custom_cnn.yaml
python -m src.train --config configs/exp_resnet50_frozen.yaml
python -m src.train --config configs/exp_resnet50_finetune.yaml
python -m src.param_count --model b
python -m src.gradient_tape_step --config configs/exp_resnet50_frozen.yaml --steps 15
```

## Team & Roles

| Role | Owner | Work Package |
|------|-------|-------------|
| 1. Tech Lead | `@Jolynenotsobad` | Problem formulation, repo structure, configs, `train.py`, PR merges, final results table |
| 2. Data Engineer | `@xZiadBozu` | `src/data.py`, leak-free patient splits, augmentation, class-weight ablations |
| 3. Baseline & Analysis Engineer | `@abdelrhmanwael000` | EDA notebook, baselines, Model A (`src/models.py`) |
| 4. Model Architect | `@elserafyyousef4-tech` | Models B & C (`src/models.py`), `src/param_count.py`, `src/gradient_tape_step.py`, `report/models_b_c.md` |
| 5. Experimentation Engineer | `Ahmed Abdelaziz` | `src/logger.py`, learning-curve plots, optimizer comparison runs |
| 6. Evaluation & Deployment Engineer | `@abdelrahman77mohammad-ops` | `src/evaluate.py`, `src/predict.py`, error analysis, demo app |

## Citation & Ethics

```bibtex
@article{rajpurkar2017mura,
  title={MURA: Large Dataset for Abnormality Detection in Musculoskeletal Radiographs},
  author={Rajpurkar, Pranav and Irvin, Jeremy and Bagul, Aarti and others},
  journal={arXiv preprint arXiv:1712.06957},
  year={2017}
}
```

This model is a **course project** and is **not a clinical diagnostic tool**.

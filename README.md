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

## Results — Baselines (Checkpoint 2, Validation Split n = 5,477)

| Model | Accuracy | Normal Recall | Abnormal Recall | Precision | F1 (Abnormal) | Macro-F1 | $\kappa$ | ROC-AUC | Study $\kappa$ |
|-------|----------|---------------|-----------------|-----------|---------------|----------|----------|---------|--------------|
| `MajorityBaseline` | 0.5943 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3728 | 0.0000 | 0.5000 | 0.0000 |
| `LogisticBaseline_unweighted` | 0.5759 | 0.8037 | 0.2421 | 0.4571 | 0.3166 | 0.5045 | 0.0495 | 0.5415 | 0.0406 |
| `LogisticBaseline_balanced` | 0.5348 | 0.5558 | **0.5041** | 0.4365 | 0.4678 | **0.5273** | **0.0584** | 0.5412 | **0.0808** |

> Applying training-only `class_weight='balanced'` increases Abnormal Recall from **24.21% to 50.41%** (+26.20 pp) and raises Macro-F1 and $\kappa$. Linear pixel models remain near $\kappa < 0.10$, motivating spatial CNNs (Models A–C) in Milestone 3.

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
│   ├── models.py                    # Baselines + Models A, B, C
│   ├── train.py                     # One-command training CLI
│   ├── evaluate.py                  # Metrics, confusion matrix, ROC, errors
│   └── predict.py                   # Single-image inference
├── tests/
│   └── test_pipeline.py
├── experiments/
│   ├── experiment_log.csv           # Checkpoint 2 baseline log
│   ├── baseline_results.csv
│   └── *.png                        # Saved EDA & baseline plots
├── models/
├── app/
│   └── app.py
└── report/
    └── README.md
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
```

## Team & Roles

| Role | Owner | Work Package |
|------|-------|-------------|
| 1. Tech Lead | `@Jolynenotsobad` | Problem formulation, repo structure, configs, `train.py`, PR merges, final results table |
| 2. Data Engineer | `@xZiadBozu` | `src/data.py`, leak-free patient splits, augmentation, class-weight ablations |
| 3. Baseline & Analysis Engineer | TBD | EDA notebook, baselines, Model A (`src/models.py`) |
| 4. Model Architect | TBD | Models B & C (`src/models.py`), hand parameter counts, `tf.GradientTape` step |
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

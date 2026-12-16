# Evaluation on the validation split (Evaluation & Deployment, Checkpoint 3)

Code: `src/evaluate.py` (`evaluate_model`, `per_class_metrics`, plots, `worst_predictions`).
Outputs for each model are in `experiments/eval/<model>/` and the summary is in `experiments/eval/val_results.csv`.

- Split: the patient-level validation split from `data.py` (5,477 images, 3,255 normal / 2,222 abnormal).
  The test split was not used.
- Models: Model A from the `model_a_custom_cnn` run (3 epochs, PR #8), Models B and C from Member 4's
  training runs. All three were evaluated with the same `evaluate_model` on the same images.
- Threshold 0.5 on P(abnormal).

## Image level

| model | accuracy | kappa | Normal P / R / F1 | Abnormal P / R / F1 | macro-F1 | ROC AUC |
|---|---|---|---|---|---|---|
| A (custom CNN) | 0.617 | 0.193 | 0.666 / 0.713 / 0.689 | 0.531 / 0.477 / 0.503 | 0.596 | 0.652 |
| B (frozen ResNet-50) | 0.737 | 0.430 | 0.734 / 0.875 / 0.798 | 0.745 / 0.536 / 0.624 | 0.711 | 0.789 |
| C (conv5 fine-tuned) | 0.776 | 0.524 | 0.783 / 0.861 / 0.820 | 0.761 / 0.651 / 0.702 | 0.761 | 0.826 |

Confusion matrices (rows = true, columns = predicted):

| | A: pred Normal | A: pred Abnormal | B: pred Normal | B: pred Abnormal | C: pred Normal | C: pred Abnormal |
|---|---|---|---|---|---|---|
| true Normal | 2320 | 935 | 2848 | 407 | 2802 | 453 |
| true Abnormal | 1162 | 1060 | 1031 | 1191 | 776 | 1446 |

- A is better than the logistic baseline (kappa 0.193 vs 0.058, AUC 0.652 vs 0.541), but its abnormal recall is a bit
  lower (0.477 vs 0.504) and its accuracy is only 2 points above always predicting normal (0.617 vs 0.594).
  It misses more than half of the abnormal images
  and gives about twice the false alarms of B and C.
- C finds 255 more abnormal images than B (1446 vs 1191) for 46 more false alarms (453 vs 407).
- A only had 3 epochs from random weights and its train and validation loss were still going down, so it is
  undertrained and not at its limit. B and C start from ImageNet features.

Plots: `confusion_matrix.png` and `roc_curve.png` in each model folder.

## Study level

Mean P(abnormal) over the images of a study, then threshold 0.5 (MURA labels are per study).

| model | accuracy | kappa | abnormal recall | normal recall | ROC AUC |
|---|---|---|---|---|---|
| A | 0.643 | 0.217 | 0.432 | 0.776 | 0.678 |
| B | 0.770 | 0.486 | 0.550 | 0.909 | 0.822 |
| C | 0.805 | 0.576 | 0.668 | 0.891 | 0.849 |

Averaging the views of a study raises kappa for all three (+0.02 for A, +0.06 for B, +0.05 for C).
For A the gain comes only from the normal studies, its abnormal recall drops from 0.477 to 0.432.

## 20 worst predictions

`worst_predictions.png` / `.csv` in each folder (biggest gap between the label and P(abnormal)).

- **Model A:** all 20 are missed abnormals (P between 0.08 and 0.12) from 14 studies: wrist (9), elbow (5),
  hand, finger and forearm (2 each). 9 of them clearly show hardware (wrist and forearm plates, elbow pins,
  radial head implants) and 2 are in a cast or splint, so A misses cases that are easy to see.
  Many are small or rotated films on a large black background.
- **Model B:** 11 missed abnormals and 9 false alarms, spread over elbow (6), shoulder (5), wrist (4),
  forearm (3), humerus and finger.
- **Model C:** 15 of the 20 are normal studies predicted abnormal with P > 0.97, the other 5 are missed
  abnormals (wrist and forearm, P < 0.03). 12 of those 15 false alarms show orthopedic hardware
  (plates, screws or a shoulder prosthesis), and two elbow images look like they have a cast.
  These are follow-up films that are labeled normal, so the model has learned "metal = abnormal".
  The missed abnormals are subtle cases and some are several views in one image.

A and C fail in opposite ways on hardware: A does not react to it, C reacts to it too much.

## Result

Model C is the best of the three on validation in every metric except normal recall (B is 0.014 higher at
image level), so it is the candidate for the final model.

## Threshold for Model C (Checkpoint 4)

`src/tune_threshold.py` on the same validation split, the test split was not used. All thresholds from 0.20 to 0.60
are in `experiments/eval/model_c/threshold_sweep.csv` (plot in `threshold_sweep.png`).

| Threshold | Abnormal recall | Normal recall | Precision | Kappa | Missed abnormals | False alarms | Study recall | Study kappa |
|---|---|---|---|---|---|---|---|---|
| 0.30 | 0.801 | 0.662 | 0.618 | 0.442 | 443 | 1099 | 0.816 | 0.460 |
| 0.35 | 0.760 | 0.729 | 0.657 | 0.477 | 534 | 882 | 0.777 | 0.506 |
| **0.40** | 0.716 | 0.781 | 0.690 | 0.493 | 632 | 714 | 0.739 | 0.542 |
| 0.45 | 0.685 | 0.822 | 0.725 | 0.511 | 701 | 578 | 0.703 | 0.570 |
| 0.50 | 0.651 | 0.861 | 0.761 | 0.524 | 776 | 453 | 0.668 | 0.576 |

Kappa is best at 0.50 and drops slowly below it. Because missing an abnormal radiograph carries a higher clinical cost than a false alarm, the team agreed on **0.40** (`--max-kappa-drop 0.035`). Compared with 0.50, threshold 0.40 catches 144 more abnormal images (raising abnormal recall from 0.651 to 0.716 and study-level recall from 0.668 to 0.739) for 261 additional false alarms and a 0.030 drop in image-level kappa (0.524 to 0.493).

This is for the current Model C. The threshold has to be verified again (validation only) if the final model changes.

## Inference time and model size

Model C: 210.7 MB on disk, median 102 ms per image (mean 111 ms, 50 runs) on a Colab T4 GPU. The time covers
reading the image, preprocessing and prediction, one image at a time (`src/measure_inference.py`).
To be measured again on the final model.

## Next

- Threshold is agreed at **0.40** (re-verify on validation only if the final model changes), then run the held-out test split once.
- Hardware cases are worth checking as a separate group (how many normals with hardware get flagged).
- If there is time, train A for more epochs to see how far it gets without pretrained weights.

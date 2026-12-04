# Evaluation on the validation split (Evaluation & Deployment, Checkpoint 3)

Code: `src/evaluate.py` (`evaluate_model`, `per_class_metrics`, plots, `worst_predictions`).
Outputs for each model are in `experiments/eval/<model>/` and the summary is in `experiments/eval/val_results.csv`.

- Split: the patient-level validation split from `data.py` (5,477 images, 3,255 normal / 2,222 abnormal).
  The test split was not used.
- Models: `model_b.keras` and `model_c.keras` from Member 4's training runs. Model A is not evaluated yet
  because there is no trained `model_a.keras`; it will be added with the same notebook cell.
- Threshold 0.5 on P(abnormal).

## Image level

| model | accuracy | kappa | Normal P / R / F1 | Abnormal P / R / F1 | macro-F1 | ROC AUC |
|---|---|---|---|---|---|---|
| B (frozen ResNet-50) | 0.737 | 0.430 | 0.734 / 0.875 / 0.798 | 0.745 / 0.536 / 0.624 | 0.711 | 0.789 |
| C (conv5 fine-tuned) | 0.776 | 0.524 | 0.783 / 0.861 / 0.820 | 0.761 / 0.651 / 0.702 | 0.761 | 0.826 |

Confusion matrices (rows = true, columns = predicted):

| | B: pred Normal | B: pred Abnormal | C: pred Normal | C: pred Abnormal |
|---|---|---|---|---|
| true Normal | 2848 | 407 | 2802 | 453 |
| true Abnormal | 1031 | 1191 | 776 | 1446 |

C finds 255 more abnormal images than B (1446 vs 1191) for 46 more false alarms (453 vs 407).
Plots: `confusion_matrix.png` and `roc_curve.png` in each model folder.

## Study level

Mean P(abnormal) over the images of a study, then threshold 0.5 (MURA labels are per study).

| model | accuracy | kappa | abnormal recall | normal recall | ROC AUC |
|---|---|---|---|---|---|
| B | 0.770 | 0.486 | 0.550 | 0.909 | 0.822 |
| C | 0.805 | 0.576 | 0.668 | 0.891 | 0.849 |

Averaging the views of a study helps both models (kappa +0.06 for B, +0.05 for C).

## 20 worst predictions

`worst_predictions.png` / `.csv` in each folder (biggest gap between the label and P(abnormal)).

- **Model B:** 11 missed abnormals and 9 false alarms, spread over elbow (6), shoulder (5), wrist (4),
  forearm (3), humerus and finger.
- **Model C:** 15 of the 20 are normal studies predicted abnormal with P > 0.97, the other 5 are missed
  abnormals (wrist and forearm, P < 0.03). 12 of those 15 false alarms show orthopedic hardware
  (plates, screws or a shoulder prosthesis), and two elbow images look like they have a cast.
  These are follow-up films that are labeled normal, so the model has learned "metal = abnormal".
  The missed abnormals are subtle cases and some are several views in one image.

## Next

- Abnormal recall is the weak point (0.65 for C). For triage the threshold could be lowered,
  chosen on this validation split, before looking at the test set.
- Hardware cases are worth checking as a separate group (how many normals with hardware get flagged).
- Add Model A when it is trained.

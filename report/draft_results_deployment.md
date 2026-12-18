# Draft: results and deployment (sections 6 and 7 of the report)

Sections 6.1 to 6.3 start with validation, where all choices were made. The test split (5,554 images) was used once, after the
freeze. Tables and figures come from `notebooks/02_results.ipynb`.

## 6. Results and error analysis

### 6.1 Comparison of the models

All models were evaluated on the same patient-level validation split (5,477 images from 2,023 studies, 3,255 normal and
2,222 abnormal) at threshold 0.5. Since 59% of the images are normal, accuracy alone is misleading: a model that always
answers "normal" gets 0.594. We therefore report Cohen's kappa and the recall of the abnormal class.

| model | accuracy | kappa | abnormal recall | normal recall | macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Majority class | 0.594 | 0.000 | 0.000 | 1.000 | 0.373 | 0.500 |
| Logistic regression (balanced) | 0.535 | 0.058 | 0.504 | 0.556 | 0.527 | 0.541 |
| A: custom CNN | 0.617 | 0.193 | 0.477 | 0.713 | 0.596 | 0.652 |
| B: frozen ResNet-50 | 0.737 | 0.430 | 0.536 | 0.875 | 0.711 | 0.789 |
| C: conv5 fine-tuned | 0.776 | 0.524 | 0.651 | 0.861 | 0.761 | 0.826 |
| **Final, 3 seeds, threshold 0.45** | 0.775 ± 0.008 | 0.529 ± 0.011 | 0.688 ± 0.039 | 0.835 ± 0.039 | 0.764 ± 0.005 | 0.838 ± 0.002 |

Pretrained features give the biggest improvement (A to B, +0.24 kappa), and fine-tuning the last stage adds another
+0.09. Model C finds 255 more abnormal images than B for 46 more false alarms. Model A was trained for only 3 epochs, so
its numbers are not the limit of that architecture. Averaging the probabilities of all views of a study raises the kappa
of Model C from 0.524 to 0.576.

The ablations (section 5, details in `report/models_b_c.md`) point the same way. Changing the units, dropout or activation of
the head on the frozen base keeps kappa between 0.438 and 0.466. With the same head, epochs and seed, fine-tuning conv5
raises kappa from 0.448 to 0.518 and abnormal recall from 0.581 to 0.721.

The final model (`configs/exp_final.yaml`) is Model C trained for 5 epochs from ImageNet weights. Seed 2025 had the best kappa on
validation and it is the one evaluated on test:

| model (test split) | accuracy | kappa | abnormal recall | normal recall | macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Majority class | 0.598 | 0.000 | 0.000 | 1.000 | 0.374 | 0.500 |
| Logistic regression (balanced) | 0.541 | 0.068 | 0.505 | 0.565 | 0.532 | 0.548 |
| A: custom CNN | 0.621 | 0.199 | 0.481 | 0.716 | 0.599 | 0.646 |
| B: frozen ResNet-50 | 0.727 | 0.402 | 0.511 | 0.872 | 0.696 | 0.778 |
| **Final model, threshold 0.45** | **0.782** | **0.539** | **0.671** | 0.858 | **0.769** | **0.826** |

The test results are very close to validation (kappa 0.539 vs 0.540, abnormal recall 0.671 vs 0.680). The final model finds 357
more abnormal images than B for 47 more false alarms, partly because of its lower threshold. It still misses 735 of the 2,232
abnormal images. At study level the kappa is 0.591 and the abnormal recall 0.691.

### 6.2 Decision threshold

In triage a missed abnormal image costs more than a false alarm, so we looked at thresholds below 0.5 on validation. We
chose the threshold with the highest abnormal recall whose kappa is at most 0.02 below the best one, which is 0.45.
Compared with 0.5, abnormal recall goes from 0.651 to 0.685 (75 more abnormal images found) and kappa from 0.524 to
0.511, with 125 more false alarms. We checked it again
on the 3 seeds of the final model: at 0.45 the mean kappa is 0.529 against 0.533 at 0.5, so we kept it.

### 6.3 Body parts

Final model on the test split, threshold 0.45:

| body part | images | abnormal recall | normal recall | kappa | AUC |
|---|---|---|---|---|---|
| Forearm | 251 | 0.674 | 0.981 | 0.698 | 0.902 |
| Wrist | 1536 | 0.713 | 0.881 | 0.604 | 0.856 |
| Finger | 771 | 0.725 | 0.815 | 0.540 | 0.825 |
| Humerus | 178 | 0.658 | 0.869 | 0.537 | 0.848 |
| Elbow | 738 | 0.527 | 0.952 | 0.504 | 0.825 |
| Shoulder | 1239 | 0.749 | 0.710 | 0.459 | 0.785 |
| Hand | 841 | 0.468 | 0.906 | 0.408 | 0.767 |

The hand is the weakest part: more than half of the abnormal hands are missed. For the shoulder the model does the opposite
and flags 29% of the normal images. The validation breakdown of A, B and C is in `report/body_part_analysis.md`.

### 6.4 Error analysis

We looked at 40 errors of the final model on test: the 20 most confident ones and 20 random ones
(`experiments/eval_test/error_analysis.csv`). The reasons are our own reading of the images, not a radiologist's.

| reason | 20 worst | 20 random |
|---|---|---|
| metal hardware (plates, screws, wires, prosthesis) | 17 | 2 |
| cast or splint | 2 | 0 |
| unusual view or exposure | 1 | 4 |
| dark or low contrast film | 0 | 7 |
| subtle finding, nothing obvious to us | 0 | 5 |
| false alarm with no visible reason | 0 | 2 |

**Most common confident mistake:** all 20 worst errors are false alarms with P > 0.99, and 17 show hardware in studies that are
labeled normal. They come from only 11 studies. The model has learned that metal means abnormal. The random errors are
different: 13 of 20 are missed abnormals, mostly on dark films or with subtle findings.

**Fix:** mark the training images that show hardware and train with a second output for it, so that the model can tell metal
apart from an abnormal finding.

## 7. Deployment

### 7.1 Inference

`predict_single()` in `src/predict.py` takes the path of one image and returns the class and P(abnormal). It resizes the
image to 224x224 and scales it to 0-1 like the validation pipeline. The ImageNet normalization is inside the saved
ResNet-50 models, so it cannot be forgotten at inference. The model is loaded once and kept in memory.

### 7.2 Demo

`app/app.py` is a Gradio page that calls the same function. The user uploads an X-ray and gets the decision, the
probability of both classes and the time it took. The threshold starts at 0.45 and can be changed with a slider, which
shows the trade-off between missed abnormalities and false alarms. The page says that it is a course project and not a
medical device.

![demo](demo_screenshot.png)

### 7.3 Speed and size

| model | size on disk | median time per image | mean time per image | hardware |
|---|---|---|---|---|
| Final model | 210.7 MB | 135 ms | 133 ms | Colab T4 |

Measured over 50 runs, one image at a time, including reading and preprocessing the file.

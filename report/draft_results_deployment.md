# Draft: results and deployment (sections 6 and 7 of the report)

Numbers are from the validation split. `TODO` marks what has to wait for the final model and the test split.
Tables and figures come from `notebooks/02_results.ipynb`.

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
| Final model, test split (3 seeds) | TODO | TODO | TODO | TODO | TODO | TODO |

Pretrained features give the biggest improvement (A to B, +0.24 kappa), and fine-tuning the last stage adds another
+0.09. Model C finds 255 more abnormal images than B for 46 more false alarms. Model A was trained for only 3 epochs, so
its numbers are not the limit of that architecture. Averaging the probabilities of all views of a study raises the kappa
of Model C from 0.524 to 0.576.

The ablations (section 5, details in `report/models_b_c.md`) point the same way. Changing the units, dropout or activation of
the head on the frozen base keeps kappa between 0.438 and 0.466. With the same head, epochs and seed, fine-tuning conv5
raises kappa from 0.448 to 0.518 and abnormal recall from 0.581 to 0.721.

### 6.2 Decision threshold

In triage a missed abnormal image costs more than a false alarm, so we looked at thresholds below 0.5 on validation. We
chose the threshold with the highest abnormal recall whose kappa is at most 0.02 below the best one, which is 0.45.
Compared with 0.5, abnormal recall goes from 0.651 to 0.685 (75 more abnormal images found) and kappa from 0.524 to
0.511, with 125 more false alarms. TODO: check again if the final model is not this Model C.

### 6.3 Body parts

| body part | images | abnormal recall | normal recall | kappa | AUC |
|---|---|---|---|---|---|
| Elbow | 738 | 0.644 | 0.928 | 0.593 | 0.862 |
| Humerus | 180 | 0.793 | 0.796 | 0.587 | 0.841 |
| Forearm | 274 | 0.660 | 0.881 | 0.557 | 0.800 |
| Wrist | 1419 | 0.694 | 0.854 | 0.555 | 0.849 |
| Shoulder | 1274 | 0.855 | 0.573 | 0.425 | 0.831 |
| Finger | 741 | 0.546 | 0.852 | 0.414 | 0.811 |
| Hand | 851 | 0.421 | 0.938 | 0.411 | 0.747 |

Model C at threshold 0.45. The hand is the weakest part: more than half of the abnormal hands are missed. For the shoulder
the model does the opposite and flags 43% of the normal images.

`report/body_part_analysis.md` has the same breakdown for A, B and C at threshold 0.5. It uses `model_c_ablation_base` as C,
so the numbers differ, but hand and shoulder are the problem parts there too. TODO: keep one table, for the final model.

### 6.4 Error analysis

TODO: at least 20 errors from the test split, grouped by reason, with the most common mistake and one fix.

On validation, 15 of the 20 worst predictions of Model C are false alarms with P > 0.97, and 12 of them show orthopedic
hardware (plates, screws or a prosthesis) in follow-up images that are labeled normal. The other 5 are subtle
abnormalities in the wrist and forearm.

## 7. Deployment

### 7.1 Inference

`predict_single()` in `src/predict.py` takes the path of one image and returns the class and P(abnormal). It resizes the
image to 224x224 and scales it to 0-1 like the validation pipeline. The ImageNet normalization is inside the saved
ResNet-50 models, so it cannot be forgotten at inference. The model is loaded once and kept in memory.

### 7.2 Demo

`app/app.py` is a Gradio page that calls the same function. The user uploads an X-ray and gets the decision, the
probability of both classes and the time it took. The threshold starts at 0.45 and can be changed with a slider, which
shows the trade-off between missed abnormalities and false alarms. The page says that it is a course project and not a
medical device. TODO: screenshot with the final model.

### 7.3 Speed and size

| model | size on disk | median time per image | mean time per image | hardware |
|---|---|---|---|---|
| Model C | 210.7 MB | 102 ms | 111 ms | Colab T4 |
| Final model | TODO | TODO | TODO | TODO |

Measured over 50 runs, one image at a time, including reading and preprocessing the file.

# Models B and C (Model Architect, Checkpoint 3)

Code: `src/models.py` (`build_model_b`, `build_model_c`, `compile_model`),
`src/param_count.py`, `src/gradient_tape_step.py`, tests in `tests/test_models_bc.py`.

## Architecture

Both models use the same network:

```
input 224x224x3 (0-1, from data.py)
-> Rescaling(255) -> Normalization(mean = ImageNet BGR means)   # = resnet50.preprocess_input for x-rays
-> ResNet-50 base (ImageNet weights, include_top=False)          # output 7x7x2048
-> GlobalAveragePooling2D                                         # 2048
-> Dense(256, relu)
-> Dropout(0.5)
-> Dense(1, sigmoid)                                              # P(abnormal)
```

| | Model B | Model C |
|---|---|---|
| ResNet-50 base | fully frozen | conv5 stage unfrozen (conv layers only, batch norm stays frozen) |
| trained layers | head only | conv5 + head |
| learning rate | 1e-4 (`exp_resnet50_frozen.yaml`) | 1e-5 (`exp_resnet50_finetune.yaml`) |
| start weights | ImageNet | ImageNet, or the trained Model B (`build_model_c(cfg, weights_from=...)`) |

## Why these choices

- **ResNet-50 (not VGG16):** the configs already use ResNet-50. Without the top it has more parameters than the VGG16 conv part (23.6M vs 14.7M), but it is more accurate on ImageNet (about 75% vs 71% top-1 in the Keras table) and the skip connections + batch norm make it easier to fine-tune.
- **Preprocessing inside the model:** data.py gives pixels in 0-1, but the ImageNet weights expect `x*255 - mean` (BGR). X-rays are grayscale (R = G = B) so the channel flip does nothing and Rescaling + Normalization give exactly the same input as `preprocess_input` (checked in the tests). No Lambda layer, so `predict.py` can load the saved model without custom code.
- **GlobalAveragePooling instead of Flatten:** Flatten of 7x7x2048 = 100,352 features would need 100,353 x 256 = 25.7M weights in the next Dense layer. GAP gives 2048 features, so the head is only 524,801 parameters, which is much less likely to overfit ~26k training images.
- **Dense(256) units:** reduces the 2048 ImageNet features to a smaller task-specific representation. 256 is enough for a binary decision and keeps the head small (2048 units would be 4.2M parameters).
- **ReLU in the hidden layer:** does not saturate for positive inputs, so gradients don't vanish, and it is cheap. **Sigmoid at the output:** one output in [0, 1] that we read as P(abnormal), which is what the evaluation and predict.py use.
- **Binary cross-entropy loss:** it is the negative log-likelihood of a Bernoulli output, so it is the matching loss for one sigmoid unit. The class weights from data.py (normal 0.84, abnormal 1.24) are passed so the 60/40 imbalance does not push the model towards "normal" (missing an abnormal x-ray is the worse error).
- **Dropout 0.5:** the new Dense layer is the only part trained from scratch, so it is where overfitting happens. 0.5 is the usual value for fully connected layers. No dropout in the pretrained base.
- **Frozen batch norm (`base(x, training=False)`):** with batch size 32, the batch statistics are noisy and would overwrite the ImageNet moving mean/variance. Keeping BN in inference mode also when conv5 is unfrozen is the standard way to fine-tune.
- **Model C unfreezes only conv5 with lr 1e-5:** early stages learn generic edges and textures that transfer well; the last stage is the most ImageNet-specific, so that is the part worth adapting to x-rays. A small learning rate changes the pretrained weights slowly instead of destroying them. Starting C from the trained B is better because a random head would send large gradients into conv5 at the start.

## Parameter count by hand

Formulas: Conv2D `(kh*kw*C_in + 1)*C_out`, Dense `(n_in + 1)*n_out`,
BatchNorm `4*C` (gamma, beta trainable + moving mean, moving var not trainable).
Rescaling, Normalization (fixed mean), pooling, ReLU, Add, Dropout, ZeroPadding: 0.

### Head (same in B and C)

| layer | output shape | formula | my count | summary count |
|---|---|---|---|---|
| to_0_255 (Rescaling) | (None, 224, 224, 3) | 0 | 0 | 0 |
| imagenet_mean (Normalization) | (None, 224, 224, 3) | 0 (fixed mean, no weights) | 0 | 0 |
| resnet50 (base) | (None, 7, 7, 2048) | see below | 23,587,712 | 23,587,712 |
| gap (GlobalAveragePooling2D) | (None, 2048) | 0 | 0 | 0 |
| fc (Dense) | (None, 256) | (2048 + 1) * 256 | 524,544 | 524,544 |
| dropout | (None, 256) | 0 | 0 | 0 |
| abnormal_prob (Dense) | (None, 1) | (256 + 1) * 1 | 257 | 257 |
| **total** | | | **24,112,513** | **24,112,513** |

### ResNet-50 base

A bottleneck block with input C_in, middle width m and output 4m has
1x1 conv `(C_in+1)*m`, 3x3 conv `(9m+1)*m`, 1x1 conv `(m+1)*4m` and three BN layers `4m + 4m + 16m`.
The first block of each stage also has the shortcut 1x1 conv `(C_in+1)*4m` + BN `16m`.

| stage | blocks | first block (with shortcut) | each other block | stage total |
|---|---|---|---|---|
| conv1 | 7x7 conv + BN | (7*7*3+1)*64 + 4*64 = 9,472 + 256 | - | 9,728 |
| conv2 (m=64, in 64) | 3 | 4,160 + 36,928 + 16,640 + 16,640 (convs) + 2,560 (BN) = 76,928 | 16,448 + 36,928 + 16,640 + 1,536 = 71,552 | 76,928 + 2*71,552 = 220,032 |
| conv3 (m=128, in 256) | 4 | 32,896 + 147,584 + 66,048 + 131,584 + 5,120 = 383,232 | 65,664 + 147,584 + 66,048 + 3,072 = 282,368 | 383,232 + 3*282,368 = 1,230,336 |
| conv4 (m=256, in 512) | 6 | 131,328 + 590,080 + 263,168 + 525,312 + 10,240 = 1,520,128 | 262,400 + 590,080 + 263,168 + 6,144 = 1,121,792 | 1,520,128 + 5*1,121,792 = 7,129,088 |
| conv5 (m=512, in 1024) | 3 | 524,800 + 2,359,808 + 1,050,624 + 2,099,200 + 20,480 = 6,054,912 | 1,049,088 + 2,359,808 + 1,050,624 + 12,288 = 4,471,808 | 6,054,912 + 2*4,471,808 = 14,998,528 |
| **total** | | | | **23,587,712** |

All 108 layers with parameters were checked one by one with `python -m src.param_count --model b`
(and `--model c`): the count from the formula equals `layer.count_params()` for every layer.

### Trainable vs non-trainable

| | total | trainable | non-trainable |
|---|---|---|---|
| Model B | 24,112,513 | 524,801 (head) | 23,587,712 (whole base) |
| Model C | 24,112,513 | 15,478,273 = 14,953,472 (conv5 convs) + 524,801 (head) | 8,634,240 = conv1-conv4 (8,589,184) + conv5 BN (45,056) |

### Model A (custom CNN, from Member 3's `build_model_a`)

Convs have no bias (`use_bias=False`, the batch norm after them has its own beta), so Conv2D is `kh*kw*C_in*C_out`.

| layer | output shape | formula | my count | summary count |
|---|---|---|---|---|
| conv_block1 (Conv2D) | (None, 224, 224, 32) | 3*3*3 * 32 | 864 | 864 |
| bn_block1 | (None, 224, 224, 32) | 4 * 32 | 128 | 128 |
| pool_block1 (MaxPooling2D) | (None, 112, 112, 32) | 0 | 0 | 0 |
| conv_block2 (Conv2D) | (None, 112, 112, 64) | 3*3*32 * 64 | 18,432 | 18,432 |
| bn_block2 | (None, 112, 112, 64) | 4 * 64 | 256 | 256 |
| pool_block2 (MaxPooling2D) | (None, 56, 56, 64) | 0 | 0 | 0 |
| conv_block3 (Conv2D) | (None, 56, 56, 128) | 3*3*64 * 128 | 73,728 | 73,728 |
| bn_block3 | (None, 56, 56, 128) | 4 * 128 | 512 | 512 |
| pool_block3 (MaxPooling2D) | (None, 28, 28, 128) | 0 | 0 | 0 |
| conv_block4 (Conv2D) | (None, 28, 28, 256) | 3*3*128 * 256 | 294,912 | 294,912 |
| bn_block4 | (None, 28, 28, 256) | 4 * 256 | 1,024 | 1,024 |
| gap (GlobalAveragePooling2D) | (None, 256) | 0 | 0 | 0 |
| fc_hidden (Dense) | (None, 64) | (256 + 1) * 64 | 16,448 | 16,448 |
| abnormal_prob (Dense) | (None, 1) | (64 + 1) * 1 | 65 | 65 |
| **total** | | | **406,369** | **406,369** |

ReLU and Dropout layers have 0 parameters. Trainable 405,409, non-trainable 960 (BN moving mean/variance: 2 * (32+64+128+256)).
Checked with `python -m src.param_count --model-path <model_a.keras> --name model_a`.

### All three models

| | total | trainable | non-trainable |
|---|---|---|---|
| Model A | 406,369 | 405,409 | 960 |
| Model B | 24,112,513 | 524,801 | 23,587,712 |
| Model C | 24,112,513 | 15,478,273 | 8,634,240 |

Model A trains ~0.8x as many weights as Model B's head but all of them from scratch;
Model C trains 38x more weights than A, but starts from ImageNet features.

## Manual training step with GradientTape

`src/gradient_tape_step.py` does one training step by hand (forward pass in a `tf.GradientTape`,
binary cross-entropy with class weights, `tape.gradient`, `optimizer.apply_gradients`) and repeats it
on one fixed batch of 32 training x-rays with Model B (ImageNet weights, Adam lr 1e-3).
If the step is correct, the loss on that batch has to go down.

Run on Colab (CPU, about 10 s per step):

```
python -m src.gradient_tape_step --config configs/exp_resnet50_frozen.yaml --steps 15 --batch-size 32 --lr 1e-3
```

The batch is the first batch of the shuffled training split (32 images, 18 abnormal), no augmentation.
Losses are in `experiments/gradient_tape/losses.csv`:

| step | loss | step | loss | step | loss |
|---|---|---|---|---|---|
| 1 | 0.9993 | 6 | 0.2578 | 11 | 0.1908 |
| 2 | 0.8771 | 7 | 0.2489 | 12 | 0.1006 |
| 3 | 0.6002 | 8 | 0.1466 | 13 | 0.1298 |
| 4 | 0.5598 | 9 | 0.1342 | 14 | 0.0735 |
| 5 | 0.2930 | 10 | 0.1815 | 15 | 0.0744 |

The loss goes from 0.9993 to 0.0744, so the manual step (gradients + update) works.
It is not perfectly smooth (steps 10-11 and 13 go up a bit) because dropout is active with
`training=True`, so every forward pass drops different units of the Dense layer.
This is the model memorising one batch on purpose; it checks that the training step is
correct, it says nothing about validation performance.

## Training runs (validation split)

Trained on Colab (T4 GPU) with the repo pipeline (`prepare_data`, `build_model_b` / `build_model_c`,
`compile_model`), class weights, train-only augmentation, seed 42. Model C starts from the trained
Model B weights. Both runs are in `experiments/log.csv` (same columns as train.py writes) and the
per-epoch curves are in `experiments/history/`. The saved models (`model_b.keras`, `model_c.keras`)
are not in git (`models/` is ignored); they are passed to the evaluation separately.

These runs used dropout 0.5. The updated configs set `dropout_rate: 0.3`, which `build_model_b/c`
now read, so a run through `train.py` uses 0.3. `train.py` finds `build_model_b` / `build_model_c`
by name and passes `cfg`; to start C from a trained B there, add `init_from: models/<model_b file>.keras`
under `model:` in `exp_resnet50_finetune.yaml`.

| | epochs | lr | trainable params | train time | val acc | val kappa | abnormal recall | normal recall | macro-F1 | val AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Model B | 5 | 1e-4 | 524,801 | 38 min | 0.737 | 0.430 | 0.536 | 0.875 | 0.711 | 0.789 |
| Model C | 3 | 1e-5 | 15,478,273 | 23 min | 0.776 | 0.524 | 0.651 | 0.861 | 0.761 | 0.826 |

(baselines for comparison: logistic regression kappa 0.05-0.06, AUC 0.54.)

- Unfreezing conv5 helps on almost every metric, most on abnormal recall (+11.5 points) and kappa (+0.09);
  only normal recall drops a little (0.875 -> 0.861).
  With a frozen base the ImageNet features are not specific enough for x-ray abnormalities.
- Model B's val loss went from 0.567 to 0.531 by epoch 4 and was flat at epoch 5 (0.535), so the
  frozen model is close to its limit; C gets more from 3 epochs of fine-tuning than B from 5.
- Abnormal recall is still lower than normal recall at threshold 0.5 even with class weights.
  For triage a lower threshold could be chosen on the validation set later.
- Each epoch took about 7-9 min on Colab. B (forward pass only through the base) and C (backprop
  through conv5) take almost the same time per step (~0.54 vs ~0.56 s), so the limit is the CPU input
  pipeline (PNG decoding + augmentation in tf.data), not the GPU.

## Milestone 4: ablations on the frozen ResNet-50

All runs use `configs/exp_resnet50_frozen.yaml` (Adam, lr 5e-4, batch 32, 5 epochs, seed 42, class weights,
augmentation). The base run is Dense(256), relu, dropout 0.3, and every other run changes one thing with a
`src.train` flag (`--dense-units`, `--dropout`, `--activation`). The activation is the one of the hidden Dense layer,
the output is always sigmoid.

The numbers are from `src.evaluate` on the validation split (5,477 images, threshold 0.5). The test set was not used.
The saved model is the epoch with the lowest val loss, while `log.csv` has the last epoch, so for some runs the two differ.

| run | change | best epoch | accuracy | kappa | abnormal recall | normal recall | macro-F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| `arch_base` | - | 5 | 0.742 | 0.448 | **0.581** | 0.853 | 0.722 | 0.794 |
| `arch_units64` | 64 units | 4 | 0.744 | 0.438 | 0.512 | 0.902 | 0.713 | 0.795 |
| `arch_units512` | 512 units | 3 | 0.744 | 0.446 | 0.550 | 0.877 | 0.719 | 0.795 |
| `drop_00` | dropout 0 | 4 | **0.754** | **0.466** | 0.557 | 0.888 | **0.729** | **0.802** |
| `drop_05` | dropout 0.5 | 5 | 0.741 | 0.444 | 0.573 | 0.856 | 0.720 | 0.793 |
| `act_tanh` | tanh | 4 | 0.739 | 0.440 | 0.566 | 0.858 | 0.717 | 0.794 |
| `act_sigmoid` | sigmoid | 3 | 0.739 | 0.441 | 0.572 | 0.854 | 0.718 | 0.791 |

- **Dense units:** accuracy and AUC are almost the same for 64, 256 and 512. 64 units has the lowest abnormal recall (0.512)
  and 512 has twice the head parameters of 256 without a better result, so we keep 256.
- **Dropout:** no dropout has the best kappa (0.466), but its val loss goes from 0.521 at epoch 4 to 0.560 at epoch 5,
  so it depends on stopping at the right epoch. With 0.3 and 0.5 the last epoch was the best one. 0.3 and 0.5 are about equal.
- **Activation:** relu, tanh and sigmoid are very close (kappa 0.448, 0.440, 0.441). With only one hidden layer on top of the
  frozen base there is little room for vanishing gradients, so it makes sense that the choice does not matter much here.
- **How much to trust this:** every run has one seed and the differences are small. Inside one run the abnormal recall on
  validation moves more between epochs (0.46 to 0.73 for `arch_units512`) than it does between the runs. So we can say that the
  head settings matter little, not that one of them is the winner. We keep the base: it has the highest abnormal recall.

### Frozen (B) vs fine-tuned (C)

The Milestone 3 models were not trained the same way (C started from the trained B and B used lr 1e-4 and dropout 0.5).
Ziad's `model_c_ablation_base` is a closer match to `arch_base`: same head, dropout 0.3, 5 epochs, seed 42, class weights and
augmentation, and both start from ImageNet.

| | trainable params | lr | accuracy | kappa | abnormal recall | normal recall | macro-F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| frozen (`arch_base`) | 524,801 | 5e-4 | 0.742 | 0.448 | 0.581 | 0.853 | 0.722 | 0.794 |
| conv5 fine-tuned (`model_c_ablation_base`) | 15,478,273 | 1e-5 | 0.767 | 0.518 | 0.721 | 0.798 | 0.759 | 0.833 |

Fine-tuning conv5 gives +0.07 kappa and +14 points of abnormal recall, and loses about 5 points of normal recall.
All the head changes above stay between 0.438 and 0.466 kappa, so unfreezing conv5 helps more than any of them.
The learning rate is still different, but that is on purpose: 5e-4 would be too high for the pretrained weights.

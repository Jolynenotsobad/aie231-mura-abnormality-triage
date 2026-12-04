"""
gradient_tape_step.py — A manual training step with tf.GradientTape on Model B.

train_step() does by hand what model.fit does for one batch:
  1. forward pass inside a GradientTape
  2. binary cross-entropy loss (with the class weights as sample weights)
  3. gradients of the loss w.r.t. the trainable weights
  4. optimizer update

The step is repeated on one fixed batch of training images, so the loss should
go down step after step. The losses are saved to experiments/gradient_tape/.

Usage:
    python -m src.gradient_tape_step --config configs/exp_resnet50_frozen.yaml --steps 15

Authors: Team — Model Architect work package.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

OUT_DIR = "experiments/gradient_tape"


def train_step(model, optimizer, loss_fn, x, y, sample_weight=None) -> float:
    """One manual training step. Returns the loss before the update."""
    import tensorflow as tf

    with tf.GradientTape() as tape:
        probs = model(x, training=True)
        loss = loss_fn(y, probs, sample_weight=sample_weight)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss)


def run_steps(model, x, y, steps: int = 15, lr: float = 1e-3, sample_weight=None, verbose: bool = True):
    """Repeat train_step on the same batch and return the list of losses."""
    import tensorflow as tf

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    y = tf.reshape(tf.cast(y, tf.float32), (-1, 1))

    losses = []
    for step in range(1, steps + 1):
        loss = train_step(model, optimizer, loss_fn, x, y, sample_weight=sample_weight)
        losses.append(loss)
        if verbose:
            print(f"step {step:2d}   loss {loss:.4f}")
    return losses


def save_losses(losses, out_dir: str = OUT_DIR, title: str = "GradientTape steps on one batch") -> str:
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    steps = np.arange(1, len(losses) + 1)
    pd.DataFrame({"step": steps, "loss": losses}).to_csv(os.path.join(out_dir, "losses.csv"), index=False)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(steps, losses, marker="o")
    ax.set_xlabel("step")
    ax.set_ylabel("binary cross-entropy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "loss_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual GradientTape training steps on Model B")
    parser.add_argument("--config", type=str, default="configs/exp_resnet50_frozen.yaml")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    args = parser.parse_args()

    import tensorflow as tf

    from src.data import load_config, prepare_data, set_global_seed
    from src.models import build_model_b

    cfg = load_config(args.config)
    cfg["training"]["batch_size"] = args.batch_size
    # same batch every step, so no random augmentation
    cfg["augmentation"]["enabled"] = False
    set_global_seed(int(cfg.get("seed", 42)))

    data = prepare_data(cfg=cfg, data_root=args.data_root, build_tf=True)
    x, y = next(iter(data["train_ds"]))
    weights = data["class_weights"]
    sample_weight = tf.gather(tf.constant([weights[0], weights[1]], tf.float32), tf.cast(y, tf.int32))
    print(f"batch: {x.shape[0]} training images, {int(tf.reduce_sum(y))} abnormal")

    model = build_model_b(cfg)
    losses = run_steps(model, x, y, steps=args.steps, lr=args.lr, sample_weight=sample_weight)
    path = save_losses(losses, args.out_dir)

    print(f"\nloss went from {losses[0]:.4f} to {losses[-1]:.4f}", "(down)" if losses[-1] < losses[0] else "(NOT down)")
    print(f"saved {path}")


if __name__ == "__main__":
    main()

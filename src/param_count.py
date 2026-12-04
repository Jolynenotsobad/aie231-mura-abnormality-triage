"""
param_count.py — Parameter count of every layer by formula, compared with Keras.

For each layer we write the formula, compute the count from it, and put it next
to what Keras reports (the numbers model.summary() shows). Nested models like the
ResNet-50 base are expanded layer by layer.

Formulas:
  Conv2D               (k_h * k_w * C_in + 1) * C_out      (+1 is the bias)
  Dense                (n_in + 1) * n_out
  BatchNormalization   4 * C   (gamma, beta trainable + moving mean, moving var)
  everything else      0       (pooling, activation, add, dropout, padding, rescaling,
                                normalization with a fixed mean)

Usage:
    python -m src.param_count --model b
    python -m src.param_count --model c
    python -m src.param_count --model-path models/model_a.keras --name model_a

Authors: Team — Model Architect work package.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

OUT_DIR = "experiments/param_counts"


def _shape(t) -> str:
    return str(tuple(t.shape))


def layer_formula(layer):
    """Return (formula string, count from the formula, trainable part) for one layer."""
    from tensorflow import keras

    kind = type(layer).__name__

    if isinstance(layer, keras.layers.Conv2D) and not isinstance(layer, keras.layers.DepthwiseConv2D):
        kh, kw = layer.kernel_size
        c_in = int(layer.input.shape[-1])
        c_out = int(layer.filters)
        if layer.use_bias:
            formula = f"({kh}*{kw}*{c_in} + 1) * {c_out}"
            count = (kh * kw * c_in + 1) * c_out
        else:
            formula = f"{kh}*{kw}*{c_in} * {c_out}"
            count = kh * kw * c_in * c_out
        return formula, count, count if layer.trainable else 0

    if isinstance(layer, keras.layers.Dense):
        n_in = int(layer.input.shape[-1])
        n_out = int(layer.units)
        if layer.use_bias:
            formula = f"({n_in} + 1) * {n_out}"
            count = (n_in + 1) * n_out
        else:
            formula = f"{n_in} * {n_out}"
            count = n_in * n_out
        return formula, count, count if layer.trainable else 0

    if isinstance(layer, keras.layers.BatchNormalization):
        c = int(layer.input.shape[-1])
        n_affine = int(layer.center) + int(layer.scale)
        formula = f"{n_affine + 2} * {c}"
        count = (n_affine + 2) * c
        # moving mean and variance are never trainable
        return formula, count, n_affine * c if layer.trainable else 0

    if layer.count_params() == 0:
        return "0", 0, 0

    # a layer type not covered above, flag it so it gets checked by hand
    return f"? ({kind})", None, None


def param_table(model, prefix: str = "") -> pd.DataFrame:
    """One row per layer: layer, type, output shape, formula, my count, keras count."""
    from tensorflow import keras

    rows = []
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            rows.extend(param_table(layer, prefix=f"{prefix}{layer.name}/").to_dict("records"))
            continue
        formula, count, trainable = layer_formula(layer)
        try:
            out_shape = _shape(layer.output)
        except (AttributeError, ValueError):
            out_shape = "?"
        rows.append(
            {
                "layer": prefix + layer.name,
                "type": type(layer).__name__,
                "output_shape": out_shape,
                "formula": formula,
                "my_count": count,
                "summary_count": layer.count_params(),
                "my_trainable": trainable,
            }
        )
    return pd.DataFrame(rows)


def summarize(model, table: pd.DataFrame) -> dict:
    """Totals from the formulas vs the totals Keras reports."""
    import numpy as np

    keras_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    keras_total = int(model.count_params())
    return {
        "my_total": int(table["my_count"].sum()),
        "keras_total": keras_total,
        "my_trainable": int(table["my_trainable"].sum()),
        "keras_trainable": keras_trainable,
        "my_non_trainable": int(table["my_count"].sum() - table["my_trainable"].sum()),
        "keras_non_trainable": keras_total - keras_trainable,
        "all_layers_match": bool((table["my_count"] == table["summary_count"]).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameter count by formula vs model.summary()")
    parser.add_argument("--model", choices=["b", "c"], help="build model B or C from its config")
    parser.add_argument("--model-path", type=str, help="or load a saved .keras model (e.g. model A)")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    args = parser.parse_args()

    from src.data import load_config

    if args.model_path:
        from tensorflow import keras

        model = keras.models.load_model(args.model_path, compile=False)
        name = args.name or os.path.splitext(os.path.basename(args.model_path))[0]
    elif args.model:
        from src.models import build_model_b, build_model_c

        config = {"b": "configs/exp_resnet50_frozen.yaml", "c": "configs/exp_resnet50_finetune.yaml"}[args.model]
        cfg = load_config(config)
        # the number of parameters does not depend on the values, so no need to download weights
        cfg.setdefault("model", {})["weights"] = None
        model = build_model_b(cfg) if args.model == "b" else build_model_c(cfg)
        name = args.name or f"model_{args.model}"
    else:
        parser.error("give --model b/c or --model-path")

    model.summary()
    table = param_table(model)
    totals = summarize(model, table)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"{name}.csv")
    table.to_csv(csv_path, index=False)

    with_params = table[table["summary_count"] > 0]
    print(f"\n{name}: {len(table)} layers, {len(with_params)} with parameters")
    print(with_params.tail(8).to_string(index=False))
    print()
    for k, v in totals.items():
        print(f"  {k:20s} {v:,}" if isinstance(v, int) and not isinstance(v, bool) else f"  {k:20s} {v}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()

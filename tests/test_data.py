"""Tests for src/data.py using a tiny fake MURA folder (no real data needed).

Run:  pytest tests/test_data.py -q
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data import check_no_leakage, compute_class_weights, get_datasets, load_splits


def _make_fake_mura(root, n_train_patients=40, n_valid_patients=10, seed=0):
    rng = np.random.default_rng(seed)
    base = root / "MURA-v1.1"
    pid = 1
    for split, n in (("train", n_train_patients), ("valid", n_valid_patients)):
        rows = []
        for _ in range(n):
            part = rng.choice(["XR_WRIST", "XR_ELBOW"])
            for study in range(1, int(rng.integers(1, 3)) + 1):
                tag = "positive" if rng.random() < 0.35 else "negative"
                d = base / split / part / f"patient{pid:05d}" / f"study{study}_{tag}"
                d.mkdir(parents=True, exist_ok=True)
                for im in range(1, int(rng.integers(1, 4)) + 1):
                    arr = rng.integers(0, 255, (60, 80), dtype=np.uint8)
                    p = d / f"image{im}.png"
                    Image.fromarray(arr).save(p)
                    rows.append(f"MURA-v1.1/{split}/{part}/patient{pid:05d}/study{study}_{tag}/image{im}.png")
            pid += 1
        pd.Series(rows).to_csv(base / f"{split}_image_paths.csv", index=False, header=False)
    return root


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = _make_fake_mura(tmp_path_factory.mktemp("mura"))
    return {"data": {"data_dir": str(root), "image_size": 32, "batch_size": 8,
                     "val_fraction": 0.25, "use_class_weights": True, "augment": True},
            "seed": 7}


def test_no_patient_in_two_splits(cfg):
    splits = load_splits(cfg)
    ids = {k: set(v["patient_id"]) for k, v in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert "PASS" in check_no_leakage(splits)


def test_leakage_check_catches_a_leak(cfg):
    splits = load_splits(cfg)
    leaky = dict(splits)
    leaky["val"] = pd.concat([splits["val"], splits["train"].head(3)])
    with pytest.raises(AssertionError, match="LEAKAGE"):
        check_no_leakage(leaky)


def test_split_is_reproducible(cfg):
    a, b = load_splits(cfg), load_splits(cfg)
    assert a["val"]["path"].tolist() == b["val"]["path"].tolist()


def test_pixels_scaled_and_shapes(cfg):
    ds = get_datasets(cfg)
    x, y = next(iter(ds.val))
    assert x.shape[1:] == (32, 32, 3)
    assert 0.0 <= float(x.numpy().min()) and float(x.numpy().max()) <= 1.0
    assert set(np.unique(y.numpy())) <= {0.0, 1.0}


def test_class_weights_toggle(cfg):
    on = get_datasets(cfg)
    assert set(on.class_weights) == {0, 1}
    assert on.class_weights[1] > on.class_weights[0]  # abnormal is the minority here
    off_cfg = {**cfg, "data": {**cfg["data"], "use_class_weights": False}}
    assert get_datasets(off_cfg).class_weights is None


def test_class_weights_formula():
    w = compute_class_weights([0] * 80 + [1] * 20)
    assert w[0] == pytest.approx(100 / (2 * 80))
    assert w[1] == pytest.approx(100 / (2 * 20))


def test_augmentation_only_on_train_and_switchable(cfg):
    import tensorflow as tf
    from src.data import _make_augmenter

    on = get_datasets(cfg)
    # val is never augmented: two passes are identical
    assert np.array_equal(next(iter(on.val))[0].numpy(), next(iter(on.val))[0].numpy())

    # the augmenter really changes an asymmetric image, and keeps pixels in [0, 1]
    img = np.zeros((1, 32, 32, 3), np.float32)
    img[:, :8, :16, :] = 1.0
    aug = _make_augmenter(0)
    outs = [aug(tf.constant(img), training=True).numpy() for _ in range(10)]
    assert any(not np.array_equal(o, img) for o in outs)
    assert all(o.min() >= 0.0 and o.max() <= 1.0 + 1e-6 for o in outs)

    # switch off: train pipeline has no augmentation map (same element count either way)
    off = get_datasets({**cfg, "data": {**cfg["data"], "augment": False}})
    assert off.info["augment"] is False and on.info["augment"] is True

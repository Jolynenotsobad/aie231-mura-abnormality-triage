"""Tests for Role 3 per-body-part validation breakdown script."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")

import pytest

from src.body_part_analysis import (
    BODY_PART_COLUMNS,
    collect_body_part_table,
    plot_body_part_comparison,
)


def test_collect_and_plot_body_part_breakdown(tmp_path):
    """collect_body_part_table reads metrics.json and plot_body_part_comparison saves PNG."""
    eval_dir = tmp_path / "eval"
    for run_id, k_elbow, k_hand in [("model_a", 0.25, 0.12), ("arch_base", 0.50, 0.30)]:
        run_dir = eval_dir / run_id
        run_dir.mkdir(parents=True)
        payload = {
            "model": run_id,
            "by_body_part": {
                "XR_ELBOW": {
                    "n_images": 100,
                    "n_studies": 40,
                    "accuracy": 0.75,
                    "normal_recall": 0.85,
                    "recall": 0.60,
                    "macro_f1": 0.72,
                    "kappa": k_elbow,
                    "auc": 0.80,
                    "study_level": {"kappa": k_elbow + 0.03, "recall": 0.62},
                },
                "XR_HAND": {
                    "n_images": 120,
                    "n_studies": 45,
                    "accuracy": 0.70,
                    "normal_recall": 0.90,
                    "recall": 0.40,
                    "macro_f1": 0.64,
                    "kappa": k_hand,
                    "auc": 0.72,
                    "study_level": {"kappa": k_hand + 0.02, "recall": 0.42},
                },
            },
        }
        (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    df = collect_body_part_table(
        eval_dir=str(eval_dir),
        runs=[("Model A", "model_a"), ("Model B", "arch_base"), ("Missing", "not_there")],
    )
    assert list(df.columns) == BODY_PART_COLUMNS
    assert len(df) == 4
    assert set(df["body_part"]) == {"XR_ELBOW", "XR_HAND"}
    assert df.loc[(df["run_id"] == "arch_base") & (df["body_part"] == "XR_ELBOW"), "kappa"].iloc[0] == pytest.approx(0.50)

    png_path = str(tmp_path / "body_part.png")
    plot_body_part_comparison(df, save_path=png_path, show=False)
    assert os.path.isfile(png_path) and os.path.getsize(png_path) > 0

import pandas as pd
import pytest

from src.data import check_no_patient_leakage


def _df(ids):
    """Tiny dataframe with one image per listed patient."""
    return pd.DataFrame(
        {"patient_id": ids, "image_path": [f"{p}_{i}.png" for i, p in enumerate(ids)]}
    )


def test_clean_split_passes():
    """A split with no shared patients must pass silently."""
    check_no_patient_leakage(_df(["p1", "p2"]), _df(["p3"]), _df(["p4"]))


def test_planted_patient_leak_is_caught():
    """Planting patient p2 in both train and val must raise an AssertionError."""
    with pytest.raises(AssertionError, match="Patient leakage"):
        check_no_patient_leakage(_df(["p1", "p2"]), _df(["p2"]), _df(["p4"]))

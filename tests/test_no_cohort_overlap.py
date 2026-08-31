import numpy as np
import pandas as pd
import pytest

from src.data.cohort_splits import make_reference_holdout_split, split_by_arm


def _make_arm_frame(n: int, arm: str, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "patient_id": np.arange(n),
        "duration": rng.exponential(50, n).clip(1),
        "event": rng.randint(0, 2, n).astype(float),
        "arm": arm,
    })


@pytest.mark.parametrize("arm", ["full_code", "dnr"])
def test_reference_holdout_patient_ids_never_intersect(arm):
    df = _make_arm_frame(500, arm, seed=0 if arm == "full_code" else 1)
    ref, holdout = make_reference_holdout_split(df, test_size=0.3, seed=42)

    ref_ids = set(ref["patient_id"])
    holdout_ids = set(holdout["patient_id"])

    assert ref_ids.isdisjoint(holdout_ids)
    assert len(ref) + len(holdout) == len(df)
    assert ref_ids | holdout_ids == set(df["patient_id"])


def test_split_by_arm_produces_disjoint_reference_holdout_for_both_arms():
    full_code = _make_arm_frame(300, "full_code", seed=2)
    dnr = _make_arm_frame(300, "dnr", seed=3)
    combined = pd.concat([full_code, dnr], ignore_index=True)
    combined["patient_id"] = np.arange(len(combined))

    fc, dnr_only = split_by_arm(combined)
    assert set(fc["arm"]) == {"full_code"}
    assert set(dnr_only["arm"]) == {"dnr"}

    fc_ref, fc_holdout = make_reference_holdout_split(fc, test_size=0.3, seed=42)
    dnr_ref, dnr_holdout = make_reference_holdout_split(dnr_only, test_size=0.3, seed=42)

    assert set(fc_ref["patient_id"]).isdisjoint(set(fc_holdout["patient_id"]))
    assert set(dnr_ref["patient_id"]).isdisjoint(set(dnr_holdout["patient_id"]))
    # Cross-arm reference/holdout sets must also never intersect on patient_id,
    # since patient_id is unique across the whole dataset.
    assert set(fc_ref["patient_id"]).isdisjoint(set(dnr_ref["patient_id"]))
    assert set(fc_holdout["patient_id"]).isdisjoint(set(dnr_holdout["patient_id"]))

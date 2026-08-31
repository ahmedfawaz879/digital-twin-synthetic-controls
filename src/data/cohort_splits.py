from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.support2_loader import SUPPORT2_FEATURES


# ------------------------------------------------------------
# Split the two real clinical arms
#
# "full_code" (dnr == "no dnr") vs "dnr" (any DNR status) -- see
# src/data/support2_loader.load_support2_kaggle for arm definition.
# ------------------------------------------------------------

def split_by_arm(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a loaded SUPPORT2 dataframe into (full_code, dnr) arms."""
    full_code = df[df["arm"] == "full_code"].copy()
    dnr = df[df["arm"] == "dnr"].copy()
    return full_code, dnr


# ------------------------------------------------------------
# 8. Patient-level reference / holdout split
# ------------------------------------------------------------

def make_reference_holdout_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Patient-level leakage-free split.

    The original patient_id is preserved so overlap is checked
    using actual patient identity rather than reset positional
    indices.
    """

    if "patient_id" not in df.columns:
        raise KeyError(
            "patient_id is required for a leakage-safe split."
        )

    if not df["patient_id"].is_unique:
        raise ValueError(
            "patient_id must be unique before splitting."
        )

    ref_ids, holdout_ids = train_test_split(
        df["patient_id"].to_numpy(),
        test_size=test_size,
        random_state=seed,
    )

    # --------------------------------------------------------
    # CRITICAL LEAKAGE CHECK
    # --------------------------------------------------------

    ref_ids = set(ref_ids)
    holdout_ids = set(holdout_ids)

    overlap = ref_ids.intersection(holdout_ids)

    assert not overlap, (
        f"Patient leakage detected: "
        f"{len(overlap)} overlapping patient IDs."
    )

    ref = df[
        df["patient_id"].isin(ref_ids)
    ].copy()

    holdout = df[
        df["patient_id"].isin(holdout_ids)
    ].copy()

    # Verify actual patient identity, not DataFrame indices.
    assert set(ref["patient_id"]).isdisjoint(
        set(holdout["patient_id"])
    )

    assert (
        len(ref) + len(holdout)
        == len(df)
    )

    # Reset positional indices only AFTER the leakage check.
    ref = ref.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)

    return ref, holdout


# ------------------------------------------------------------
# Feature preparation -- impute and scale on reference data only
# ------------------------------------------------------------

def fit_and_transform_features(
    reference_df: pd.DataFrame,
    *other_dfs: pd.DataFrame,
    cols: List[str] = SUPPORT2_FEATURES,
) -> Tuple[np.ndarray, List[np.ndarray], StandardScaler, pd.Series]:
    """
    Fit preprocessing ONLY on the reference cohort, then apply the
    same preprocessing to all other cohorts.

    Handles:
      - numeric SUPPORT2 variables
      - string/binary sex values such as male/female
      - missing values
      - unseen categorical values
      - train/reference -> holdout transformation without leakage
    """

    reference_df = reference_df.copy()
    other_dfs = [df.copy() for df in other_dfs]

    # --------------------------------------------------------
    # Validate requested columns
    # --------------------------------------------------------

    missing_ref = [c for c in cols if c not in reference_df.columns]
    if missing_ref:
        raise KeyError(
            f"Reference dataframe is missing feature columns: {missing_ref}"
        )

    for i, df in enumerate(other_dfs):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"Other dataframe #{i} is missing feature columns: {missing}"
            )

    # --------------------------------------------------------
    # Build numeric preprocessing matrices.
    #
    # SUPPORT2 may represent sex as:
    #   1 / 2
    #   male / female
    #   M / F
    #
    # Encode sex explicitly before computing medians.
    # --------------------------------------------------------

    def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        X = df[cols].copy()

        # ---- sex ----
        if "sex" in X.columns:

            sex = X["sex"]

            # Numeric sex representation.
            if pd.api.types.is_numeric_dtype(sex):
                X["sex"] = pd.to_numeric(
                    sex,
                    errors="coerce",
                )

            else:
                sex_str = (
                    sex.astype(str)
                    .str.strip()
                    .str.lower()
                )

                # Canonical encoding:
                # male = 1
                # female = 0
                sex_map = {
                    "male": 1.0,
                    "m": 1.0,
                    "man": 1.0,
                    "1": 1.0,

                    "female": 0.0,
                    "f": 0.0,
                    "woman": 0.0,
                    "0": 0.0,
                }

                X["sex"] = sex_str.map(sex_map)

        # ---- all remaining features ----
        for c in X.columns:
            X[c] = pd.to_numeric(
                X[c],
                errors="coerce",
            )

        return X.astype(np.float64)

    # --------------------------------------------------------
    # Prepare reference data FIRST.
    #
    # This is critical: medians and scaler parameters are
    # learned ONLY from the reference cohort.
    # --------------------------------------------------------

    ref_numeric = prepare_features(reference_df)

    # --------------------------------------------------------
    # Compute reference-only medians.
    # --------------------------------------------------------

    medians = ref_numeric.median()

    # Defensive fallback if an entire reference feature is NaN.
    medians = medians.fillna(0.0)

    ref_filled = ref_numeric.fillna(medians)

    # --------------------------------------------------------
    # Fit scaler ONLY on reference data.
    # --------------------------------------------------------

    scaler = StandardScaler()

    ref_X = scaler.fit_transform(
        ref_filled
    ).astype(np.float32)

    # --------------------------------------------------------
    # Transform every other dataframe using the exact same
    # reference-derived medians and scaler.
    # --------------------------------------------------------

    transformed_others = []

    for df in other_dfs:

        X = prepare_features(df)

        X = X.fillna(medians)

        X_scaled = scaler.transform(
            X
        ).astype(np.float32)

        transformed_others.append(X_scaled)

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------

    assert ref_X.shape[0] == len(reference_df)
    assert ref_X.shape[1] == len(cols)

    for X, df in zip(transformed_others, other_dfs):
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(cols)

    assert np.isfinite(ref_X).all()

    for X in transformed_others:
        assert np.isfinite(X).all()

    return (
        ref_X,
        transformed_others,
        scaler,
        medians,
    )

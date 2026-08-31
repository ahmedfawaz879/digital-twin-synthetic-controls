"""
Tier A — Cox Proportional Hazards Survival Model.

Reference-only preprocessing is enforced:
    - categorical encoding is fitted deterministically
    - missing-value medians come from the reference cohort only
    - CoxPH is fitted only on the reference cohort
    - holdout data are transformed without fitting any statistics

Designed for the SUPPORT2 digital-twin experiments.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# SUPPORT2 categorical encoding
# ---------------------------------------------------------------------

SEX_MAP = {
    "male": 1.0,
    "m": 1.0,
    "man": 1.0,
    "1": 1.0,
    "female": 0.0,
    "f": 0.0,
    "woman": 0.0,
    "0": 0.0,
}


def _encode_sex(series: pd.Series) -> pd.Series:
    """Encode SUPPORT2 sex values into numeric representation."""

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    return normalized.map(SEX_MAP)


# ---------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------

def prepare_features(
    df: pd.DataFrame,
    cols: Sequence[str],
) -> pd.DataFrame:
    """
    Convert model features into a numeric DataFrame.

    No statistics are learned here.
    """

    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise KeyError(
            f"Missing feature columns: {missing}"
        )

    X = df[list(cols)].copy()

    if "sex" in X.columns:
        X["sex"] = _encode_sex(X["sex"])

    for col in X.columns:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce",
        )

    return X.astype(np.float64)


# ---------------------------------------------------------------------
# Reference-only preprocessing
# ---------------------------------------------------------------------

def fit_preprocessor(
    reference_df: pd.DataFrame,
    cols: Sequence[str],
) -> Tuple[StandardScaler, pd.Series]:
    """
    Fit preprocessing exclusively on the reference cohort.

    Returns:
        scaler:
            StandardScaler fitted on reference features.

        medians:
            Reference-only feature medians.
    """

    X_ref = prepare_features(
        reference_df,
        cols,
    )

    medians = X_ref.median()

    # Defensive fallback for completely missing features.
    medians = medians.fillna(0.0)

    X_ref = X_ref.fillna(medians)

    scaler = StandardScaler()
    scaler.fit(X_ref)

    return scaler, medians


def transform_features(
    df: pd.DataFrame,
    cols: Sequence[str],
    scaler: StandardScaler,
    medians: pd.Series,
) -> np.ndarray:
    """
    Transform data using an already-fitted reference preprocessor.

    No statistics are estimated from df.
    """

    X = prepare_features(
        df,
        cols,
    )

    medians = medians.reindex(
        list(cols)
    ).fillna(0.0)

    X = X.fillna(medians)

    X_scaled = scaler.transform(X)

    X_scaled = X_scaled.astype(np.float32)

    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Non-finite values produced during feature transformation."
        )

    return X_scaled


# ---------------------------------------------------------------------
# CoxPH model
# ---------------------------------------------------------------------

def fit_coxph(
    reference_df: pd.DataFrame,
    cols: Sequence[str],
) -> Tuple[CoxPHFitter, StandardScaler, pd.Series]:
    """
    Fit Tier A CoxPH using reference data only.

    Returns:
        cph:
            Fitted lifelines CoxPH model.

        scaler:
            Reference-fitted StandardScaler.

        medians:
            Reference-only imputation medians.
    """

    required = set(cols) | {
        "duration",
        "event",
    }

    missing = [
        c for c in required
        if c not in reference_df.columns
    ]

    if missing:
        raise KeyError(
            f"Reference dataframe missing columns: {missing}"
        )

    scaler, medians = fit_preprocessor(
        reference_df,
        cols,
    )

    # CoxPH is conventionally fit on the feature scale used
    # by the model. Using the same preprocessing as the digital
    # twin pipeline keeps the training/prediction path explicit.
    X = transform_features(
        reference_df,
        cols,
        scaler,
        medians,
    )

    fit_df = pd.DataFrame(
        X,
        columns=list(cols),
        index=reference_df.index,
    )

    fit_df["duration"] = pd.to_numeric(
        reference_df["duration"],
        errors="coerce",
    )

    fit_df["event"] = pd.to_numeric(
        reference_df["event"],
        errors="coerce",
    )

    valid = (
        np.isfinite(fit_df["duration"])
        & (fit_df["duration"] > 0)
        & np.isfinite(fit_df["event"])
    )

    fit_df = fit_df.loc[valid].copy()

    if len(fit_df) == 0:
        raise ValueError(
            "No valid observations remain for CoxPH fitting."
        )

    cph = CoxPHFitter()

    cph.fit(
        fit_df,
        duration_col="duration",
        event_col="event",
    )

    return cph, scaler, medians


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

def predict_survival_at(
    cph: CoxPHFitter,
    df: pd.DataFrame,
    cols: Sequence[str],
    scaler: StandardScaler,
    medians: pd.Series,
    checkpoints: Sequence[float],
) -> pd.DataFrame:
    """
    Predict survival probabilities at specified time checkpoints.

    Returns:
        DataFrame:
            rows    = patients
            columns = checkpoint times
    """

    X = transform_features(
        df,
        cols,
        scaler,
        medians,
    )

    X_df = pd.DataFrame(
        X,
        columns=list(cols),
        index=df.index,
    )

    survival = cph.predict_survival_function(
        X_df,
        times=list(checkpoints),
    )

    survival = survival.T.copy()

    survival.index = df.index
    survival.columns = list(checkpoints)

    return survival.clip(
        lower=0.0,
        upper=1.0,
    )


def predict_risk(
    cph: CoxPHFitter,
    df: pd.DataFrame,
    cols: Sequence[str],
    scaler: StandardScaler,
    medians: pd.Series,
) -> np.ndarray:
    """
    Return CoxPH partial hazard as a risk score.

    Higher value = higher predicted hazard/risk.
    """

    X = transform_features(
        df,
        cols,
        scaler,
        medians,
    )

    X_df = pd.DataFrame(
        X,
        columns=list(cols),
        index=df.index,
    )

    risk = cph.predict_partial_hazard(
        X_df
    )

    return np.asarray(
        risk
    ).reshape(-1)


__all__ = [
    "fit_preprocessor",
    "transform_features",
    "fit_coxph",
    "predict_survival_at",
    "predict_risk",
    "prepare_features",
]

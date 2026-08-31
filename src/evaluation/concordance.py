# ============================================================
# DISCRIMINATION: HARRELL'S C-INDEX
# ============================================================
#
# Separate from calibration.
#
# IMPORTANT:
#   - CoxPH uses reference-derived preprocessing (fit_coxph's scaler
#     + medians, from src.models.tier_a_coxph).
#   - Holdout data are NEVER used to fit any statistics.
#   - sex is encoded consistently as male=1 / female=0.
#   - Higher risk must correspond to shorter survival.
# ============================================================

from typing import List

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from src.models.tier_a_coxph import predict_risk
from src.models.tier_b_deephit_style import DiscreteTimeSurvivalNet, deephit_predict_survival_at


def compute_concordance_index_pair(
    cph: CoxPHFitter,
    dh: DiscreteTimeSurvivalNet,
    X: np.ndarray,
    bin_edges: np.ndarray,
    cph_scaler: StandardScaler,
    cph_medians: pd.Series,
    holdout_df: pd.DataFrame,
    cols: List[str],
):
    """Compute Harrell's C-index for both tiers against one holdout set.

    Wraps the source notebook's per-experiment evaluation loop body
    (cell 17) as a reusable function so it can be called once per
    experiment instead of only inline in a top-level loop. Tier A risk
    now goes through src.models.tier_a_coxph.predict_risk, which applies
    the same reference-fitted scaler used by fit_coxph -- required for
    correct predictions, since CoxPH coefficients here are calibrated to
    the scaled feature space.
    """

    # ========================================================
    # Tier A: CoxPH
    # ========================================================

    cph_risk = predict_risk(
        cph,
        holdout_df,
        cols,
        cph_scaler,
        cph_medians,
    )

    # lifelines concordance_index expects:
    #   larger predicted value = LONGER survival
    #
    # CoxPH partial hazard is larger for HIGHER risk,
    # therefore negate it.
    c_cph = concordance_index(
        holdout_df["duration"].values,
        -cph_risk,
        holdout_df["event"].values,
    )

    # ========================================================
    # Tier B: DeepHit-style
    # ========================================================

    dh_surv_180 = deephit_predict_survival_at(
        dh,
        X,
        bin_edges,
        (180,),
    )[180].to_numpy()

    # Survival probability is HIGHER for lower risk.
    #
    # Convert to a risk score:
    #     risk = 1 - S(180)
    #
    # Higher risk -> shorter survival.
    dh_risk_180 = 1.0 - dh_surv_180

    c_dh = concordance_index(
        holdout_df["duration"].values,
        -dh_risk_180,
        holdout_df["event"].values,
    )

    return float(c_cph), float(c_dh)

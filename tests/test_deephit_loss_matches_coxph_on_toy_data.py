"""Verification test named in the source notebook's Sec. 9 credibility
assessment: "a numerical unit test comparing Tier B's predicted survival
function against Tier A's CoxPH baseline on the *same* reference
population, where they should broadly agree if both are correctly
implemented."
"""

import numpy as np
import pandas as pd

from src.models.tier_a_coxph import fit_coxph, predict_survival_at
from src.models.tier_b_deephit_style import deephit_predict_survival_at, make_time_bins, train_discrete_time_model
from src.utils.config import Config

FEATURES = ["age", "sex", "severity"]


def _make_toy_cohort(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    age = rng.normal(65, 10, n)
    sex = rng.choice([0.0, 1.0], n)
    severity = rng.normal(0, 1, n)

    linear_pred = 0.02 * (age - 65) + 0.5 * severity
    duration = rng.exponential(scale=np.exp(-linear_pred) * 100).clip(1, 400)
    censor_time = rng.exponential(scale=150, size=n)
    event = (duration <= censor_time).astype(float)
    duration = np.minimum(duration, censor_time)

    return pd.DataFrame({
        "patient_id": np.arange(n),
        "age": age,
        "sex": sex,
        "severity": severity,
        "duration": duration,
        "event": event,
    })


def test_deephit_survival_broadly_agrees_with_coxph_on_toy_data():
    cfg = Config(hidden_dim=16, epochs=60, batch_size=64, n_time_bins=10, checkpoints=(30, 60, 90))
    cohort = _make_toy_cohort(n=800, seed=0)

    cph, cph_scaler, cph_medians = fit_coxph(cohort, FEATURES)

    X = cohort[FEATURES].to_numpy(dtype=np.float32)
    bin_edges = make_time_bins(cohort["duration"].values, cfg.n_time_bins)
    dh_model = train_discrete_time_model(
        X, cohort["duration"].values, cohort["event"].values, bin_edges, cfg,
    )

    cph_surv = predict_survival_at(cph, cohort, FEATURES, cph_scaler, cph_medians, cfg.checkpoints)
    dh_surv = deephit_predict_survival_at(dh_model, X, bin_edges, cfg.checkpoints)

    for cp in cfg.checkpoints:
        mean_abs_diff = np.abs(cph_surv[cp].to_numpy() - dh_surv[cp].to_numpy()).mean()
        assert mean_abs_diff < 0.2, (
            f"Tier A (CoxPH) and Tier B (DeepHit-style) mean survival at "
            f"day {cp} disagree by {mean_abs_diff:.3f} on the same toy "
            f"reference population -- expected broad agreement if both "
            f"are correctly implemented."
        )

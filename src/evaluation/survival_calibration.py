import numpy as np
import pandas as pd

from src.utils.config import SEED, Config
from src.evaluation.bootstrap import bootstrap_km_ci


def calibration_report(model_name: str, target_name: str, predicted_survival: pd.DataFrame,
                        real_durations: np.ndarray, real_events: np.ndarray, cfg: Config) -> pd.DataFrame:
    km_ci = bootstrap_km_ci(real_durations, real_events, cfg.checkpoints, cfg.n_bootstrap, cfg.ci_alpha, SEED)
    rows = []
    for cp in cfg.checkpoints:
        mean_pred = predicted_survival[cp].mean()
        km_point, km_lo, km_hi = km_ci[cp]
        rows.append({"model": model_name, "target": target_name, "checkpoint_days": cp,
                     "mean_predicted_survival": mean_pred, "real_km_survival": km_point,
                     "real_km_ci_lo": km_lo, "real_km_ci_hi": km_hi,
                     "within_km_ci": bool(km_lo <= mean_pred <= km_hi)})
    return pd.DataFrame(rows)

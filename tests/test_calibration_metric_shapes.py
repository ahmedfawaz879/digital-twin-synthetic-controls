import numpy as np
import pandas as pd
import pytest

from src.evaluation.bootstrap import bootstrap_km_ci
from src.evaluation.survival_calibration import calibration_report
from src.utils.config import Config


@pytest.fixture
def toy_survival_data():
    rng = np.random.RandomState(0)
    n = 200
    durations = rng.exponential(60, n).clip(1)
    events = rng.randint(0, 2, n).astype(float)
    return durations, events


def test_bootstrap_km_ci_returns_point_lo_hi_per_checkpoint(toy_survival_data):
    durations, events = toy_survival_data
    checkpoints = (30, 60, 90, 180)

    result = bootstrap_km_ci(durations, events, checkpoints, n_boot=50, alpha=0.05, seed=0)

    assert set(result.keys()) == set(checkpoints)
    for cp in checkpoints:
        point, lo, hi = result[cp]
        assert 0.0 <= lo <= point <= hi <= 1.0


def test_calibration_report_has_one_row_per_checkpoint_with_expected_columns(toy_survival_data):
    durations, events = toy_survival_data
    cfg = Config(checkpoints=(30, 60, 90, 180), n_bootstrap=50)

    predicted_survival = pd.DataFrame({
        cp: np.clip(1.0 - cp / 365.0, 0.0, 1.0) * np.ones(len(durations))
        for cp in cfg.checkpoints
    })

    report = calibration_report("Toy Model", "Toy Target", predicted_survival, durations, events, cfg)

    expected_columns = {
        "model", "target", "checkpoint_days", "mean_predicted_survival",
        "real_km_survival", "real_km_ci_lo", "real_km_ci_hi", "within_km_ci",
    }
    assert set(report.columns) == expected_columns
    assert len(report) == len(cfg.checkpoints)
    assert list(report["checkpoint_days"]) == list(cfg.checkpoints)
    assert report["within_km_ci"].dtype == bool

from typing import Dict, Tuple

import numpy as np
from lifelines import KaplanMeierFitter


def bootstrap_km_ci(durations: np.ndarray, events: np.ndarray, checkpoints: Tuple[int, ...],
                     n_boot: int, alpha: float, seed: int) -> Dict[int, Tuple[float, float, float]]:
    rng = np.random.RandomState(seed)
    n = len(durations)
    point = {}
    kmf = KaplanMeierFitter().fit(durations, events)
    for cp in checkpoints:
        point[cp] = kmf.survival_function_at_times(cp).values[0]

    boot_estimates = {cp: [] for cp in checkpoints}
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            kmf_b = KaplanMeierFitter().fit(durations[idx], events[idx])
            for cp in checkpoints:
                boot_estimates[cp].append(kmf_b.survival_function_at_times(cp).values[0])
        except Exception:
            continue
    result = {}
    for cp in checkpoints:
        lo, hi = np.percentile(boot_estimates[cp], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        result[cp] = (point[cp], lo, hi)
    return result

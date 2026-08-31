import random
import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Config:
    # Data
    kaggle_fallback_dir: str = "/kaggle/input/datasets/margaritakholostova/support-ii-dataset-with-critically-ill-patients"   # optional, if UCI fetch fails offline
    max_followup_days: int = 180        # SUPPORT2's own study follow-up horizon
    n_time_bins: int = 20                # for the discrete-time Tier B model
    checkpoints: Tuple[int, ...] = (30, 60, 90, 180)   # days, for calibration reporting
    # Model
    hidden_dim: int = 64
    # Training
    lr: float = 1e-3
    epochs: int = 60
    batch_size: int = 128
    n_bootstrap: int = 1000
    ci_alpha: float = 0.05
    test_size: float = 0.3
    seed: int = SEED


CFG = Config()

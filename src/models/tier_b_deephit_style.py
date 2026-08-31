from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.utils.config import Config, DEVICE


def make_time_bins(durations: np.ndarray, n_bins: int) -> np.ndarray:
    return np.quantile(durations, np.linspace(0, 1, n_bins + 1))[1:-1]   # interior cut points


def discretize_duration(duration: float, bin_edges: np.ndarray) -> int:
    return int(np.searchsorted(bin_edges, duration))


class DiscreteTimeSurvivalNet(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, n_bins: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_bins),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # raw logits over bins; softmax + cumulative sum happens outside


def discrete_time_nll(logits: torch.Tensor, bin_idx: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Discrete-time survival negative log-likelihood (DeepHit-family,
    single risk): P(event in bin_idx) for observed events; P(survive past
    bin_idx) = sum of PMF over later bins, for censored observations."""
    pmf = torch.softmax(logits, dim=1)
    batch_idx = torch.arange(len(bin_idx))
    p_event_in_bin = pmf[batch_idx, bin_idx].clamp(min=1e-8)
    survival_mask = torch.arange(pmf.shape[1], device=pmf.device)[None, :] > bin_idx[:, None]
    p_survive_past_bin = (pmf * survival_mask).sum(dim=1).clamp(min=1e-8)
    log_lik = event * torch.log(p_event_in_bin) + (1 - event) * torch.log(p_survive_past_bin)
    return -log_lik.mean()


def train_discrete_time_model(X: np.ndarray, durations: np.ndarray, events: np.ndarray,
                               bin_edges: np.ndarray, cfg: Config) -> DiscreteTimeSurvivalNet:
    bin_idx = np.array([discretize_duration(d, bin_edges) for d in durations])
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    bin_idx_t = torch.tensor(bin_idx, dtype=torch.long, device=DEVICE)
    event_t = torch.tensor(events, dtype=torch.float32, device=DEVICE)

    model = DiscreteTimeSurvivalNet(X.shape[1], cfg.hidden_dim, cfg.n_time_bins).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    n = X_t.shape[0]
    for epoch in range(cfg.epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            optim.zero_grad()
            logits = model(X_t[idx])
            loss = discrete_time_nll(logits, bin_idx_t[idx], event_t[idx])
            loss.backward()
            optim.step()
            epoch_loss += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[Tier B] epoch {epoch+1}/{cfg.epochs}  loss={epoch_loss/n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def deephit_predict_survival_at(model: DiscreteTimeSurvivalNet, X: np.ndarray, bin_edges: np.ndarray,
                                 checkpoints: Tuple[int, ...]) -> pd.DataFrame:
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    pmf = torch.softmax(model(X_t), dim=1).cpu().numpy()
    survival_curve = 1.0 - np.cumsum(pmf, axis=1)   # P(survive past bin k) for each k
    bin_upper_edges = np.append(bin_edges, np.inf)
    out = {}
    for cp in checkpoints:
        bin_of_cp = np.searchsorted(bin_upper_edges, cp)
        bin_of_cp = min(bin_of_cp, survival_curve.shape[1] - 1)
        out[cp] = survival_curve[:, bin_of_cp]
    return pd.DataFrame(out)

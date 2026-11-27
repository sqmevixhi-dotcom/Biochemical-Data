"""Federated temperature scaling (Section 2.3) and calibration metrics.

Each site evaluates the negative log-likelihood of its validation severity labels
over a shared grid of temperatures and returns only the vector of summed NLLs.
The server selects  T* = argmin_T  sum_k NLL_k(T).
"""
import numpy as np

from .nn import log_softmax

DEFAULT_GRID = np.round(np.arange(0.50, 3.0001, 0.01), 2)


def site_nll_curve(z_sev, ysev, grid=DEFAULT_GRID):
    n = len(ysev)
    return np.array([-log_softmax(z_sev, T)[np.arange(n), ysev].sum() for T in grid])


def federated_temperature(site_curves, grid=DEFAULT_GRID):
    total = np.sum(site_curves, axis=0)
    return float(grid[int(np.argmin(total))])


def expected_calibration_error(y, p, n_bins=10):
    """ECE (equal-width bins) for a binary outcome, returned as a fraction."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)

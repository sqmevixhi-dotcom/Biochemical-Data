"""Paired tests across replicates and Holm-Bonferroni correction (Section 2.4)."""
import numpy as np
from scipy import stats


def paired_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_rel(a, b)
    return {"mean_diff": float(np.mean(a - b)), "t": float(t.statistic), "p": float(t.pvalue)}


def holm(pvalues, alpha=0.05):
    """Holm step-down adjusted p-values and rejection flags (input order preserved)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj, adj <= alpha


def mean_sd(x):
    x = np.asarray(x, float)
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0

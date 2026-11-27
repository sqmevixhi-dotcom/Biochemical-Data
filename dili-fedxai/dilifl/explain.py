"""Federated explanations (Section 2.5).

* Permutation-sampling Shapley values (Strumbelj & Kononenko, 2014):
      phi_j(x) ~= 1/P * sum_p [ f(x_{S_j^p U {j}}, z^p) - f(x_{S_j^p}, z^p) ]
  where S_j^p are the features preceding j in random ordering p and z^p is a
  local background patient drawn at random from the site's own data.
* Each site shares only its mean |phi| vector; the server aggregates
      Phi_j = sum_k n_k * Phi_j^(k) / sum_k n_k.
* Faithfulness: replace each patient's 5 most important (or 5 random) features
  with training means and record the change in prediction.
* Greedy actionable counterfactuals (Wachter et al., 2018) over a restricted set
  of clinically modifiable changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .features import recompute_derived


def shapley_permutation(f, x, background, n_perm=100, rng=None):
    """Shapley values of one instance ``x`` (1-D, model input space)."""
    rng = rng or np.random.default_rng(0)
    d = x.shape[0]
    perms = np.array([rng.permutation(d) for _ in range(n_perm)])
    zs = background[rng.integers(0, len(background), n_perm)]
    rows = np.repeat(zs[:, None, :], d + 1, axis=1)  # (P, d+1, d)
    for p in range(n_perm):
        for j in range(d):
            rows[p, j + 1:, perms[p, j]] = x[perms[p, j]]
    preds = f(rows.reshape(-1, d)).reshape(n_perm, d + 1)
    diffs = np.diff(preds, axis=1)  # marginal contribution of perms[p, j]
    phi = np.zeros(d)
    np.add.at(phi, perms.ravel(), diffs.ravel())
    return phi / n_perm


def site_shapley(f, X_explain, X_background, n_perm=100, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([shapley_permutation(f, x, X_background, n_perm, rng) for x in X_explain])


def aggregate_importance(site_mean_abs, site_n):
    w = np.asarray(site_n, float)
    return np.sum(np.asarray(site_mean_abs) * w[:, None], axis=0) / w.sum()


def faithfulness(f, X, phi, fill, k=5, seed=0):
    """Mean |change in prediction| after replacing top-k vs random-k features with ``fill``."""
    rng = np.random.default_rng(seed)
    base = f(X)
    Xt, Xr = X.copy(), X.copy()
    for i in range(len(X)):
        top = np.argsort(-np.abs(phi[i]))[:k]
        rnd = rng.choice(X.shape[1], k, replace=False)
        Xt[i, top] = fill[top]
        Xr[i, rnd] = fill[rnd]
    dt = np.abs(f(Xt) - base)
    dr = np.abs(f(Xr) - base)
    t = stats.ttest_rel(dt, dr)
    return {"delta_top": float(dt.mean()), "delta_random": float(dr.mean()), "p_value": float(t.pvalue)}


# ---- actionable counterfactuals ---------------------------------------------
ACTIONS = {
    "alcohol_use": lambda r: r.__setitem__("alcohol_use", 0.0),
    "nevirapine": lambda r: r.__setitem__("nevirapine", 0.0),
    "methotrexate": lambda r: r.__setitem__("methotrexate", 0.0),
    "amox_clav": lambda r: r.__setitem__("amox_clav", 0.0),
    "antiepileptic": lambda r: r.__setitem__("antiepileptic", 0.0),
    "herbal_supplement": lambda r: r.__setitem__("herbal_supplement", 0.0),
    "paracetamol_g_day": lambda r: r.__setitem__("paracetamol_g_day", min(r["paracetamol_g_day"], 2.0)),
    "isoniazid_mg_kg": lambda r: r.__setitem__("isoniazid_mg_kg", min(r["isoniazid_mg_kg"], 5.0)),
}


def _applicable(row, a):
    if a in ("paracetamol_g_day",):
        return row[a] > 2.0
    if a == "isoniazid_mg_kg":
        return row[a] > 5.0
    return row[a] > 0


def greedy_counterfactual(row: pd.Series, risk_fn, threshold, max_changes=2):
    """risk_fn(DataFrame of raw features) -> risk. Returns (actions, initial, final)."""
    cur = row.copy()
    r0 = float(risk_fn(cur.to_frame().T)[0])
    r = r0
    used = []
    while r >= threshold and len(used) < max_changes:
        cands = [a for a in ACTIONS if a not in used and _applicable(cur, a)]
        if not cands:
            break
        trial = []
        for a in cands:
            c = cur.copy()
            ACTIONS[a](c)
            trial.append(c)
        tdf = recompute_derived(pd.DataFrame(trial))
        risks = risk_fn(tdf)
        j = int(np.argmin(risks))
        if risks[j] >= r:  # no improving change left
            break
        used.append(cands[j])
        cur = tdf.iloc[j]
        r = float(risks[j])
    return used, r0, r


def counterfactual_summary(df_raw: pd.DataFrame, risk_fn, threshold, max_changes=2):
    res = [greedy_counterfactual(row, risk_fn, threshold, max_changes) for _, row in df_raw.iterrows()]
    n = len(res)
    if n == 0:
        return {"n_flagged": 0}
    success = np.array([r[2] < threshold for r in res])
    counts = {a: 0 for a in ACTIONS}
    for used, _, _ in res:
        for a in used:
            counts[a] += 1
    return {
        "n_flagged": n,
        "threshold": float(threshold),
        "pct_below_threshold": 100 * float(success.mean()),
        "mean_risk_before": float(np.mean([r[1] for r in res])),
        "mean_risk_after": float(np.mean([r[2] for r in res])),
        "mean_n_changes": float(np.mean([len(r[0]) for r in res])),
        "action_pct": {a: 100 * c / n for a, c in counts.items()},
    }

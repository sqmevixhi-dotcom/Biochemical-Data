"""Evaluation metrics (Table 1). All returned as percentages."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from .calibration import expected_calibration_error


def sens_at_spec(y, p, spec=0.90):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(ysev, ypat, p_sev, p_pat, p_dili=None):
    """ysev: 0/1/2, ypat: 0/1/2 (ignored where ysev == 0)."""
    ysev = np.asarray(ysev)
    y = (ysev > 0).astype(int)
    p = 1 - p_sev[:, 0] if p_dili is None else p_dili
    out = {
        "auroc": 100 * roc_auc_score(y, p),
        "auprc": 100 * average_precision_score(y, p),
        "sens_at_90spec": 100 * sens_at_spec(y, p),
        "severe_auroc": 100 * roc_auc_score((ysev == 2).astype(int), p_sev[:, 2]) if (ysev == 2).any() else np.nan,
        "severity_f1": 100 * f1_score(ysev, p_sev.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
        "ece": 100 * expected_calibration_error(y, p),
        "brier": 100 * float(np.mean((p - y) ** 2)),
    }
    m = ysev > 0
    out["pattern_f1"] = 100 * f1_score(np.asarray(ypat)[m], p_pat[m].argmax(1), average="macro",
                                       labels=[0, 1, 2], zero_division=0) if m.any() else np.nan
    return {k: float(v) for k, v in out.items()}


def evaluate_binary(y, p):
    y = np.asarray(y).astype(int)
    return {
        "auroc": 100 * float(roc_auc_score(y, p)),
        "auprc": 100 * float(average_precision_score(y, p)),
        "ece": 100 * expected_calibration_error(y, p),
        "brier": 100 * float(np.mean((p - y) ** 2)),
    }

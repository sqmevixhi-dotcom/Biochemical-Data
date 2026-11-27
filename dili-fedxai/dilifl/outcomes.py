"""Outcome definitions (Section 2.2).

DILI follows the international consensus case definition (Aithal et al., 2011):
ALT >= 5 x ULN, or ALP >= 2 x ULN, or ALT >= 3 x ULN with bilirubin > 2 x ULN.
Severity: 0 none, 1 mild-moderate, 2 severe (Hy's law, INR >= 1.5 or liver failure).
Injury pattern from R = (ALT/ULN) / (ALP/ULN): hepatocellular R >= 5,
cholestatic R <= 2, mixed 2 < R < 5.
"""
import numpy as np


def dili_definition(alt_uln, alp_uln, bili_uln):
    alt_uln, alp_uln, bili_uln = map(np.asarray, (alt_uln, alp_uln, bili_uln))
    return (alt_uln >= 5) | (alp_uln >= 2) | ((alt_uln >= 3) & (bili_uln > 2))


def r_ratio(alt_uln, alp_uln):
    return np.asarray(alt_uln) / np.maximum(np.asarray(alp_uln), 1e-9)


def pattern_from_peaks(alt_uln, alp_uln):
    """0 = hepatocellular, 1 = cholestatic, 2 = mixed."""
    r = r_ratio(alt_uln, alp_uln)
    return np.where(r >= 5, 0, np.where(r <= 2, 1, 2))

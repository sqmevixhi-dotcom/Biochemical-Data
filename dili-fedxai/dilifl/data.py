"""Per-site splits and federated standardisation (Section 2.3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SiteData:
    site: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_sites(df: pd.DataFrame, seed: int, frac=(0.70, 0.15, 0.15)) -> list[SiteData]:
    """Stratified (by severity) 70/15/15 split within each hospital."""
    rng = np.random.default_rng(seed)
    out = []
    for s in sorted(df.site.unique()):
        g = df[df.site == s]
        tr, va, te = [], [], []
        for _, gg in g.groupby("severity"):
            idx = rng.permutation(gg.index.to_numpy())
            n1 = int(round(frac[0] * len(idx)))
            n2 = int(round((frac[0] + frac[1]) * len(idx)))
            tr.append(idx[:n1]); va.append(idx[n1:n2]); te.append(idx[n2:])
        out.append(SiteData(s, df.loc[np.concatenate(tr)], df.loc[np.concatenate(va)], df.loc[np.concatenate(te)]))
    return out


class Standardiser:
    """z-scoring with mean/sd. ``from_site_sums`` builds global statistics from
    per-site sufficient statistics (n, sum x, sum x^2) without pooling records."""

    def __init__(self, mean, sd, features):
        self.mean = np.asarray(mean, float)
        self.sd = np.where(np.asarray(sd, float) < 1e-8, 1.0, sd)
        self.features = list(features)

    @staticmethod
    def site_sums(df, features):
        X = df[features].to_numpy(float)
        return len(X), X.sum(0), (X ** 2).sum(0)

    @classmethod
    def from_site_sums(cls, sums, features):
        n = sum(s[0] for s in sums)
        s1 = sum(s[1] for s in sums)
        s2 = sum(s[2] for s in sums)
        mean = s1 / n
        var = np.maximum(s2 / n - mean ** 2, 0.0) * n / max(n - 1, 1)
        return cls(mean, np.sqrt(var), features)

    @classmethod
    def fit(cls, df, features):
        return cls.from_site_sums([cls.site_sums(df, features)], features)

    def transform(self, df):
        X = df[self.features].to_numpy(float) if isinstance(df, pd.DataFrame) else np.asarray(df, float)
        return (X - self.mean) / self.sd

    def inverse(self, Z):
        return Z * self.sd + self.mean


def arrays(df, scaler):
    X = scaler.transform(df)
    ysev = df["severity"].to_numpy(int)
    ypat = np.where(df["pattern"].to_numpy(int) < 0, 0, df["pattern"].to_numpy(int))
    return X, ysev, ypat

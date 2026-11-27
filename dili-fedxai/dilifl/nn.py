"""Multi-task network in pure NumPy (Section 2.3).

Shared trunk (ReLU 64 -> ReLU 32) feeding
  * a severity head (3 classes: none / mild-moderate / severe); P(DILI) = 1 - P(none)
  * a pattern head (3 classes: hepatocellular / cholestatic / mixed), trained on DILI cases only.

Loss at site k:  L_k = CE(severity) + lambda * 1[y > 0] * CE(pattern)  (averaged over the batch).
With ``hidden=()`` the model reduces to multi-task (multinomial) logistic regression.
"""
from __future__ import annotations

import numpy as np

HEAD_KEYS = ("Ws", "bs", "Wp", "bp")


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def log_softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class MultiTaskMLP:
    def __init__(self, n_in, hidden=(64, 32), n_sev=3, n_pat=3, seed=0, lam=1.0):
        rng = np.random.default_rng(seed)
        self.hidden = tuple(hidden)
        self.lam = lam
        self.params = {}
        sizes = [n_in, *self.hidden]
        for i in range(len(self.hidden)):
            self.params[f"W{i}"] = rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1]))
            self.params[f"b{i}"] = np.zeros(sizes[i + 1])
        last = sizes[-1]
        self.params["Ws"] = rng.normal(0, np.sqrt(1.0 / last), (last, n_sev))
        self.params["bs"] = np.zeros(n_sev)
        self.params["Wp"] = rng.normal(0, np.sqrt(1.0 / last), (last, n_pat))
        self.params["bp"] = np.zeros(n_pat)

    # -- parameter helpers -----------------------------------------------------
    def get_params(self):
        return {k: v.copy() for k, v in self.params.items()}

    def set_params(self, params):
        self.params = {k: v.copy() for k, v in params.items()}

    def trunk_keys(self):
        return [k for k in self.params if k not in HEAD_KEYS]

    # -- forward / backward ----------------------------------------------------
    def forward(self, X):
        acts = [X]
        h = X
        for i in range(len(self.hidden)):
            h = np.maximum(0.0, h @ self.params[f"W{i}"] + self.params[f"b{i}"])
            acts.append(h)
        zs = h @ self.params["Ws"] + self.params["bs"]
        zp = h @ self.params["Wp"] + self.params["bp"]
        return zs, zp, acts

    def logits(self, X, batch=8192):
        zs, zp = [], []
        for i in range(0, len(X), batch):
            a, b, _ = self.forward(X[i:i + batch])
            zs.append(a)
            zp.append(b)
        return np.vstack(zs), np.vstack(zp)

    def predict(self, X, T=1.0):
        """Return dict with severity probs, pattern probs and P(DILI)."""
        zs, zp = self.logits(X)
        ps = softmax(zs, T)
        return {"p_sev": ps, "p_pat": softmax(zp), "p_dili": 1.0 - ps[:, 0], "z_sev": zs}

    def loss(self, X, ysev, ypat):
        zs, zp, _ = self.forward(X)
        return self._loss_from_logits(zs, zp, ysev, ypat)

    def _loss_from_logits(self, zs, zp, ysev, ypat):
        n = len(ysev)
        ls = -log_softmax(zs)[np.arange(n), ysev].mean()
        m = ysev > 0
        lp = 0.0
        if m.any():
            lp = -(log_softmax(zp[m])[np.arange(m.sum()), ypat[m]]).sum() / n
        return ls + self.lam * lp

    def grads(self, X, ysev, ypat):
        n = len(ysev)
        zs, zp, acts = self.forward(X)
        loss = self._loss_from_logits(zs, zp, ysev, ypat)
        g = {}
        ds = softmax(zs)
        ds[np.arange(n), ysev] -= 1.0
        ds /= n
        m = (ysev > 0).astype(float)
        dp = softmax(zp)
        yp = np.where(ysev > 0, ypat, 0)
        dp[np.arange(n), yp] -= 1.0
        dp *= (self.lam * m / n)[:, None]
        h = acts[-1]
        g["Ws"] = h.T @ ds
        g["bs"] = ds.sum(0)
        g["Wp"] = h.T @ dp
        g["bp"] = dp.sum(0)
        dh = ds @ self.params["Ws"].T + dp @ self.params["Wp"].T
        for i in reversed(range(len(self.hidden))):
            dh = dh * (acts[i + 1] > 0)
            g[f"W{i}"] = acts[i].T @ dh
            g[f"b{i}"] = dh.sum(0)
            if i > 0:
                dh = dh @ self.params[f"W{i}"].T
        return loss, g


class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params, grads, keys=None):
        self.t += 1
        keys = keys or list(grads)
        for k in keys:
            g = grads[k]
            if self.wd and k.startswith("W"):
                g = g + self.wd * params[k]
            if k not in self.m:
                self.m[k] = np.zeros_like(g)
                self.v[k] = np.zeros_like(g)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train_epoch(model, opt, X, ysev, ypat, batch_size, rng, prox=None, mu=0.0):
    """One local epoch of mini-batch Adam. ``prox``: global params for the FedProx term."""
    idx = rng.permutation(len(X))
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        _, g = model.grads(X[b], ysev[b], ypat[b])
        if prox is not None and mu > 0:
            for k in g:
                g[k] = g[k] + mu * (model.params[k] - prox[k])
        opt.step(model.params, g)

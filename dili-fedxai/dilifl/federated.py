"""Federated and non-federated training strategies (Sections 2.3-2.4).

* ``train_federated``  : FedAvg (McMahan et al., 2017), FedProx (Li et al., 2020, mu > 0)
                          and personalised heads (FedPer; Arivazhagan et al., 2019)
* ``train_local``      : one model per hospital, local data only
* ``train_centralised``: pooled-data reference
Only model parameters (and scalar validation losses) leave a site.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .nn import HEAD_KEYS, Adam, MultiTaskMLP, train_epoch


@dataclass
class TrainConfig:
    hidden: tuple = (64, 32)
    rounds: int = 80
    local_epochs: int = 1
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    lam: float = 1.0
    mu: float = 0.0              # FedProx proximal coefficient (0 = FedAvg)
    personalised: bool = False   # keep heads local (FedPer)
    seed: int = 0


@dataclass
class FedResult:
    params: dict                 # global params at the best round
    best_round: int
    history: dict = field(default_factory=dict)
    site_heads: list | None = None  # personalised heads per site


def fedavg(param_list, weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    return {k: sum(wi * p[k] for wi, p in zip(w, param_list)) for k in param_list[0]}


def train_federated(clients, n_in, cfg: TrainConfig, monitor=None):
    """clients: list of dicts with keys X, ysev, ypat, Xv, ysv, ypv (already standardised).

    monitor(model_or_params, round) -> dict of scalars, recorded in history (optional).
    """
    rng = np.random.default_rng(cfg.seed)
    glob = MultiTaskMLP(n_in, cfg.hidden, seed=cfg.seed, lam=cfg.lam)
    gparams = glob.get_params()
    local_models = [MultiTaskMLP(n_in, cfg.hidden, seed=cfg.seed, lam=cfg.lam) for _ in clients]
    opts = [Adam(cfg.lr, weight_decay=cfg.weight_decay) for _ in clients]
    heads = [{k: gparams[k].copy() for k in HEAD_KEYS} for _ in clients]
    n_train = [len(c["X"]) for c in clients]
    n_val = [len(c["Xv"]) for c in clients]

    best = (np.inf, None, -1, None)
    hist = {"val_loss": []}
    for r in range(cfg.rounds):
        new_params = []
        for k, c in enumerate(clients):
            m = local_models[k]
            p = {kk: v.copy() for kk, v in gparams.items()}
            if cfg.personalised:
                p.update({kk: heads[k][kk].copy() for kk in HEAD_KEYS})
            m.set_params(p)
            for _ in range(cfg.local_epochs):
                train_epoch(m, opts[k], c["X"], c["ysev"], c["ypat"], cfg.batch_size, rng,
                            prox=gparams if cfg.mu > 0 else None, mu=cfg.mu)
            new_params.append(m.get_params())
            if cfg.personalised:
                heads[k] = {kk: m.params[kk].copy() for kk in HEAD_KEYS}
        gparams = fedavg(new_params, n_train)

        # federated validation loss: each site reports its mean loss; server weights by n_val
        losses = []
        for k, c in enumerate(clients):
            p = dict(gparams)
            if cfg.personalised:
                p.update(heads[k])
            glob.set_params(p)
            losses.append(glob.loss(c["Xv"], c["ysv"], c["ypv"]))
        vl = float(np.average(losses, weights=n_val))
        hist["val_loss"].append(vl)
        if monitor is not None:
            glob.set_params(gparams)
            for kk, vv in monitor(glob, r, heads if cfg.personalised else None).items():
                hist.setdefault(kk, []).append(vv)
        if vl < best[0]:
            best = (vl, {kk: v.copy() for kk, v in gparams.items()}, r,
                    [{kk: v.copy() for kk, v in h.items()} for h in heads] if cfg.personalised else None)
    return FedResult(best[1], best[2], hist, best[3])


def train_single(X, ysev, ypat, Xv, ysv, ypv, n_in, cfg: TrainConfig, monitor=None):
    """Train one model on one dataset (local or pooled), selecting the best epoch on validation."""
    rng = np.random.default_rng(cfg.seed)
    m = MultiTaskMLP(n_in, cfg.hidden, seed=cfg.seed, lam=cfg.lam)
    opt = Adam(cfg.lr, weight_decay=cfg.weight_decay)
    best = (np.inf, None, -1)
    hist = {"val_loss": []}
    for ep in range(cfg.rounds * cfg.local_epochs):
        train_epoch(m, opt, X, ysev, ypat, cfg.batch_size, rng)
        vl = float(m.loss(Xv, ysv, ypv))
        hist["val_loss"].append(vl)
        if monitor is not None:
            for kk, vv in monitor(m, ep).items():
                hist.setdefault(kk, []).append(vv)
        if vl < best[0]:
            best = (vl, m.get_params(), ep)
    return FedResult(best[1], best[2], hist)


def train_local(clients, n_in, cfg: TrainConfig):
    return [train_single(c["X"], c["ysev"], c["ypat"], c["Xv"], c["ysv"], c["ypv"], n_in, cfg) for c in clients]


def train_centralised(clients, n_in, cfg: TrainConfig, monitor=None):
    cat = lambda key: np.concatenate([c[key] for c in clients])
    return train_single(cat("X"), cat("ysev"), cat("ypat"), cat("Xv"), cat("ysv"), cat("ypv"), n_in, cfg, monitor)


def build_model(params, n_in, cfg: TrainConfig, head=None):
    m = MultiTaskMLP(n_in, cfg.hidden, lam=cfg.lam)
    p = dict(params)
    if head is not None:
        p.update(head)
    m.set_params(p)
    return m

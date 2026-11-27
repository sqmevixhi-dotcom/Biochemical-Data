"""One simulation replicate: generate -> split -> train all comparators -> evaluate
-> leave-one-site-out -> prescribing-time model -> federated explanations."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

from . import calibration as cal
from .data import Standardiser, arrays, split_sites
from .explain import aggregate_importance, counterfactual_summary, faithfulness, site_shapley
from .features import ALL_FEATURES, BASELINE_FEATURES
from .federated import (TrainConfig, build_model, train_centralised, train_federated, train_local)
from .generator import GeneratorParams, cohort_summary, generate_cohort
from .metrics import evaluate, evaluate_binary


@dataclass
class ExperimentConfig:
    train: TrainConfig = field(default_factory=TrainConfig)
    fedprox_mu: float = 0.01
    temp_grid: tuple = (0.5, 3.0, 0.01)  # start, stop, step
    gbdt: dict = field(default_factory=lambda: dict(max_iter=300, learning_rate=0.05, max_depth=4,
                                                   l2_regularization=1.0, early_stopping=False))
    shap_permutations: int = 100
    shap_background: int = 50
    shap_explain: int = 50
    cf_max_changes: int = 2
    run_loso: bool = True
    run_explain: bool = True
    run_prescribing: bool = True
    generator: GeneratorParams = field(default_factory=GeneratorParams)


def _grid(cfg):
    a, b, s = cfg.temp_grid
    return np.round(np.arange(a, b + s / 2, s), 4)


def _clients(sites, features, scaler_fn):
    """scaler_fn(site_index) -> Standardiser"""
    cl = []
    for i, s in enumerate(sites):
        sc = scaler_fn(i)
        X, ys, yp = arrays(s.train, sc)
        Xv, ysv, ypv = arrays(s.val, sc)
        Xt, yst, ypt = arrays(s.test, sc)
        cl.append(dict(X=X, ysev=ys, ypat=yp, Xv=Xv, ysv=ysv, ypv=ypv, Xt=Xt, yst=yst, ypt=ypt, scaler=sc))
    return cl


def _global_scaler(sites, features, idx=None):
    idx = range(len(sites)) if idx is None else idx
    return Standardiser.from_site_sums([Standardiser.site_sums(sites[i].train, features) for i in idx], features)


def _fed_temperature(models, clients, grid):
    """models: list (one per client) of models to evaluate at that client."""
    curves = [cal.site_nll_curve(m.logits(c["Xv"])[0], c["ysv"], grid) for m, c in zip(models, clients)]
    return cal.federated_temperature(curves, grid)


def _pooled_eval(models, clients, T):
    """Evaluate on the pooled test set; models/T can be per-client lists or single objects."""
    ps, pp, ys, yp, site_res = [], [], [], [], []
    for i, c in enumerate(clients):
        m = models[i] if isinstance(models, list) else models
        t = T[i] if isinstance(T, (list, np.ndarray)) else T
        pr = m.predict(c["Xt"], t)
        ps.append(pr["p_sev"]); pp.append(pr["p_pat"]); ys.append(c["yst"]); yp.append(c["ypt"])
        site_res.append(evaluate(c["yst"], c["ypt"], pr["p_sev"], pr["p_pat"]))
    res = evaluate(np.concatenate(ys), np.concatenate(yp), np.vstack(ps), np.vstack(pp))
    return res, site_res


def run_replicate(rep: int, cfg: ExperimentConfig | None = None, verbose=True) -> dict:
    cfg = cfg or ExperimentConfig()
    t0 = time.time()
    seed = 1000 + rep
    tc = replace(cfg.train, seed=seed)
    grid = _grid(cfg)
    log = (lambda *a: print(f"[rep {rep}]", *a, flush=True)) if verbose else (lambda *a: None)

    df = generate_cohort(seed, cfg.generator)
    sites = split_sites(df, seed)
    site_ids = [s.site for s in sites]
    out = {"replicate": rep, "seed": seed, "config": _cfg_dict(cfg), "cohort": cohort_summary(df), "sites": site_ids}

    # ===================== early detection (32 features) =====================
    F = ALL_FEATURES
    d = len(F)
    gsc = _global_scaler(sites, F)
    cl = _clients(sites, F, lambda i: gsc)
    cl_local = _clients(sites, F, lambda i: Standardiser.fit(sites[i].train, F))

    def monitor(model, r, heads=None):
        res, _ = _pooled_eval(model, cl, 1.0)
        return {"test_auroc": res["auroc"]}

    models, results, site_results = {}, {}, {}

    # local MLPs (local standardisation, local temperature)
    loc = train_local(cl_local, d, tc)
    loc_models = [build_model(r.params, d, tc) for r in loc]
    loc_T = [cal.federated_temperature([cal.site_nll_curve(m.logits(c["Xv"])[0], c["ysv"], grid)], grid)
             for m, c in zip(loc_models, cl_local)]
    results["local"], site_results["local"] = _pooled_eval(loc_models, cl_local, loc_T)
    log("local", round(results["local"]["auroc"], 2))

    # FedAvg multi-task logistic regression
    tlr = replace(tc, hidden=())
    r = train_federated(cl, d, tlr)
    m = build_model(r.params, d, tlr)
    T = _fed_temperature([m] * len(cl), cl, grid)
    results["fedavg_logistic"], site_results["fedavg_logistic"] = _pooled_eval(m, cl, T)

    # FedProx MLP
    r = train_federated(cl, d, replace(tc, mu=cfg.fedprox_mu), monitor=monitor)
    m = build_model(r.params, d, tc)
    T = _fed_temperature([m] * len(cl), cl, grid)
    results["fedprox"], site_results["fedprox"] = _pooled_eval(m, cl, T)
    fedprox_curve = r.history["test_auroc"]

    # Proposed: FedAvg MLP + federated temperature scaling
    r = train_federated(cl, d, tc, monitor=monitor)
    prop = build_model(r.params, d, tc)
    T_star = _fed_temperature([prop] * len(cl), cl, grid)
    results["fedavg_uncalibrated"], _ = _pooled_eval(prop, cl, 1.0)
    results["proposed"], site_results["proposed"] = _pooled_eval(prop, cl, T_star)
    out["proposed_T"] = T_star
    out["proposed_best_round"] = r.best_round
    out["curves"] = {"fedavg_test_auroc": r.history["test_auroc"], "fedprox_test_auroc": fedprox_curve,
                     "fedavg_val_loss": r.history["val_loss"], "local_final_auroc": results["local"]["auroc"]}
    log("proposed", round(results["proposed"]["auroc"], 2), "T*", T_star)

    # Personalised heads (FedPer)
    r = train_federated(cl, d, replace(tc, personalised=True))
    per_models = [build_model(r.params, d, tc, head=h) for h in r.site_heads]
    T = _fed_temperature(per_models, cl, grid)
    results["personalised"], site_results["personalised"] = _pooled_eval(per_models, cl, T)

    # Centralised MLP (pooled data; reference only)
    r = train_centralised(cl, d, tc)
    cm = build_model(r.params, d, tc)
    zv = np.vstack([cm.logits(c["Xv"])[0] for c in cl]); yv = np.concatenate([c["ysv"] for c in cl])
    Tc = cal.federated_temperature([cal.site_nll_curve(zv, yv, grid)], grid)
    results["centralised_mlp"], site_results["centralised_mlp"] = _pooled_eval(cm, cl, Tc)

    # Centralised GBDT (pooled data; reference only)
    results["centralised_gbdt"] = _gbdt(sites, F, cfg, seed)
    log("central", round(results["centralised_mlp"]["auroc"], 2), "gbdt", round(results["centralised_gbdt"]["auroc"], 2))

    out["detection"] = results
    out["detection_by_site"] = site_results

    # ===================== leave-one-site-out =====================
    if cfg.run_loso:
        loso = {}
        for h in range(len(sites)):
            others = [i for i in range(len(sites)) if i != h]
            sc = _global_scaler(sites, F, others)
            cl4 = _clients([sites[i] for i in others], F, lambda i: sc)
            r = train_federated(cl4, d, tc)
            m = build_model(r.params, d, tc)
            T = _fed_temperature([m] * len(cl4), cl4, grid)
            Xh, ysh, yph = arrays(sites[h].test, sc)
            pr = m.predict(Xh, T)
            fed = evaluate(ysh, yph, pr["p_sev"], pr["p_pat"])
            singles = []
            for i in others:
                Xi, _, _ = arrays(sites[h].test, cl_local[i]["scaler"])
                pi = loc_models[i].predict(Xi, loc_T[i])
                singles.append(evaluate(ysh, yph, pi["p_sev"], pi["p_pat"]))
            single = {k: float(np.mean([s[k] for s in singles])) for k in singles[0]}
            loso[site_ids[h]] = {"federated": fed, "single_hospital": single,
                                 "own_local": site_results["local"][h]}
        out["loso"] = loso
        log("loso done")

    # ===================== prescribing-time model (24 features) =====================
    if cfg.run_prescribing:
        FB = BASELINE_FEATURES
        db = len(FB)
        gsb = _global_scaler(sites, FB)
        clb = _clients(sites, FB, lambda i: gsb)
        clb_local = _clients(sites, FB, lambda i: Standardiser.fit(sites[i].train, FB))
        presc = {}
        y_all = np.concatenate([(c["yst"] > 0).astype(int) for c in clb])

        lb = [build_model(r.params, db, tc) for r in train_local(clb_local, db, tc)]
        lT = [cal.federated_temperature([cal.site_nll_curve(m.logits(c["Xv"])[0], c["ysv"], grid)], grid)
              for m, c in zip(lb, clb_local)]
        p_loc = np.concatenate([m.predict(c["Xt"], t)["p_dili"] for m, c, t in zip(lb, clb_local, lT)])
        presc["local"] = evaluate_binary(y_all, p_loc)

        r = train_federated(clb, db, tc)
        pm = build_model(r.params, db, tc)
        Tb = _fed_temperature([pm] * len(clb), clb, grid)
        p_fed = np.concatenate([pm.predict(c["Xt"], Tb)["p_dili"] for c in clb])
        presc["federated"] = evaluate_binary(y_all, p_fed)
        thr = float(np.quantile(p_fed, 0.90))
        top = p_fed >= thr
        presc["federated"]["top_decile_dili_rate"] = 100 * float(y_all[top].mean())
        presc["federated"]["base_rate"] = 100 * float(y_all.mean())
        presc["federated"]["top_decile_lift"] = float(y_all[top].mean() / y_all.mean())

        r = train_centralised(clb, db, tc)
        cmb = build_model(r.params, db, tc)
        zv = np.vstack([cmb.logits(c["Xv"])[0] for c in clb]); yv = np.concatenate([c["ysv"] for c in clb])
        Tcb = cal.federated_temperature([cal.site_nll_curve(zv, yv, grid)], grid)
        presc["centralised_mlp"] = evaluate_binary(y_all, np.concatenate([cmb.predict(c["Xt"], Tcb)["p_dili"] for c in clb]))
        out["prescribing"] = presc
        log("prescribing fed AUROC", round(presc["federated"]["auroc"], 2))

    # ===================== federated explanations =====================
    if cfg.run_explain:
        out["explain"] = _explain(sites, cl, prop, T_star, gsc, F, cfg, seed,
                                  presc_model=(pm, Tb, gsb, thr) if cfg.run_prescribing else None)
        log("explanations done")

    out["runtime_sec"] = time.time() - t0
    log(f"finished in {out['runtime_sec']:.0f}s")
    return out


def _gbdt(sites, F, cfg, seed):
    tr = pd.concat([s.train for s in sites]); te = pd.concat([s.test for s in sites])
    sev = HistGradientBoostingClassifier(random_state=seed, **cfg.gbdt).fit(tr[F], tr.severity)
    d = tr[tr.dili == 1]
    pat = HistGradientBoostingClassifier(random_state=seed, **cfg.gbdt).fit(d[F], d.pattern)
    ps = sev.predict_proba(te[F]); pp = pat.predict_proba(te[F])
    ypat = np.where(te.pattern < 0, 0, te.pattern)
    return evaluate(te.severity.to_numpy(), ypat, ps, pp)


def _explain(sites, cl, model, T, scaler, F, cfg, seed, presc_model=None):
    rng = np.random.default_rng(seed + 7)
    f = lambda Z: model.predict(Z, T)["p_dili"]
    site_imp, site_n, all_phi, all_X, all_raw, bgs, site_of = [], [], [], [], [], [], []
    for k, (s, c) in enumerate(zip(sites, cl)):
        bg = c["X"][rng.choice(len(c["X"]), cfg.shap_background, replace=False)]
        ie = rng.choice(len(c["Xt"]), cfg.shap_explain, replace=False)
        Xe = c["Xt"][ie]
        phi = site_shapley(f, Xe, bg, cfg.shap_permutations, seed + k)
        site_imp.append(np.abs(phi).mean(0))  # the only thing a site shares
        site_n.append(len(Xe))
        all_phi.append(phi); all_X.append(Xe); bgs.append(bg)
        all_raw.append(s.test.iloc[ie][F].to_numpy(float)); site_of += [s.site] * len(Xe)
    fed_imp = aggregate_importance(site_imp, site_n)
    phi = np.vstack(all_phi); X = np.vstack(all_X); raw = np.vstack(all_raw)

    # pooled reference: same patients, pooled background
    pooled_phi = site_shapley(f, X, np.vstack(bgs), cfg.shap_permutations, seed + 99)
    pooled_imp = np.abs(pooled_phi).mean(0)
    rho_pooled = float(spearmanr(fed_imp, pooled_imp).correlation)
    rho_sites = {s.site: float(spearmanr(si, fed_imp).correlation) for s, si in zip(sites, site_imp)}

    faith = faithfulness(f, X, phi, fill=np.zeros(X.shape[1]), k=5, seed=seed)

    j_tb, j_alt = F.index("anti_tb_regimen"), F.index("day7_alt_uln")
    exposed = raw[:, j_tb] > 0
    rho_tb = float(spearmanr(phi[exposed, j_tb], raw[exposed, j_alt]).correlation) if exposed.sum() > 5 else float("nan")

    res = {
        "features": F,
        "federated_importance": fed_imp.tolist(),
        "pooled_importance": pooled_imp.tolist(),
        "site_importance": {s.site: si.tolist() for s, si in zip(sites, site_imp)},
        "spearman_federated_vs_pooled": rho_pooled,
        "spearman_site_vs_federated": rho_sites,
        "faithfulness": faith,
        "spearman_phi_antitb_vs_day7alt": rho_tb,
        "phi": phi.tolist(), "x_raw": raw.tolist(), "explained_site": site_of,
    }

    # counterfactuals: day-7 detection model (flag P >= 0.5)
    te = pd.concat([s.test for s in sites])
    risk_det = lambda D: model.predict(scaler.transform(D[F]), T)["p_dili"]
    p_te = risk_det(te)
    res["counterfactual_detection"] = counterfactual_summary(te[p_te >= 0.5][F].copy(), risk_det, 0.5, cfg.cf_max_changes)

    if presc_model is not None:
        pm, Tb, gsb, thr = presc_model
        FB = BASELINE_FEATURES
        risk_pr = lambda D: pm.predict(gsb.transform(D[FB]), Tb)["p_dili"]
        p_pr = risk_pr(te)
        res["counterfactual_prescribing"] = counterfactual_summary(te[p_pr >= thr][FB].copy(), risk_pr, thr, cfg.cf_max_changes)
    return res


def _cfg_dict(cfg):
    d = asdict(cfg)
    d["train"]["hidden"] = list(cfg.train.hidden)
    return d

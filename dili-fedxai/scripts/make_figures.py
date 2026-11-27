#!/usr/bin/env python
"""Reproduce manuscript Figures 2-6 from the replicate JSON files.

    python scripts/make_figures.py --indir results --outdir figures
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dilifl.generator import SITES, generate_cohort  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
LABEL = {s.id: f"{s.id} {s.name}" for s in SITES}


def fig2(rep, out):
    df = generate_cohort(rep["seed"])
    ex = {"Anti-TB regimen": df.anti_tb_regimen > 0, "Nevirapine": df.nevirapine > 0,
          "Methotrexate": df.methotrexate > 0, "Amoxicillin-clavulanate": df.amox_clav > 0,
          "Antiepileptic": df.antiepileptic > 0, "Paracetamol > 4 g/day": df.paracetamol_g_day > 4,
          "Chemotherapy": df.chemotherapy > 0, "Herbal supplement": df.herbal_supplement > 0}
    sites = rep["sites"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    w = 0.8 / len(ex)
    for j, (name, m) in enumerate(ex.items()):
        ax[0].bar(np.arange(len(sites)) + j * w - 0.4 + w / 2, [100 * m[df.site == s].mean() for s in sites], w, label=name)
    ax[0].set_xticks(range(len(sites)), [LABEL[s] for s in sites], rotation=15)
    ax[0].set_ylabel("Patients exposed (%)"); ax[0].set_title("(a) Hepatotoxic drug exposure by institution")
    ax[0].legend(fontsize=7, ncol=2)
    bottom = np.zeros(len(sites))
    for i, (pn, col) in enumerate(zip(["Hepatocellular", "Cholestatic", "Mixed"], ["#c0392b", "#f1c97a", "#7fb3d5"])):
        v = np.array([100 * ((df.site == s) & (df.pattern == i)).sum() / (df.site == s).sum() for s in sites])
        ax[1].bar(range(len(sites)), v, bottom=bottom, color=col, label=pn); bottom += v
    ax[1].scatter(range(len(sites)), [100 * (df[df.site == s].severity == 2).mean() for s in sites],
                  marker="D", color="k", zorder=3, label="Severe DILI")
    ax[1].set_xticks(range(len(sites)), [LABEL[s] for s in sites], rotation=15)
    ax[1].set_ylabel("Patients (%)"); ax[1].set_title("(b) DILI incidence by injury pattern, and severe DILI")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_heterogeneity.png"), dpi=200); plt.close(fig)


def fig3(reps, out):
    rep = reps[0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    c = rep["curves"]
    ax[0].plot(np.arange(1, len(c["fedavg_test_auroc"]) + 1), c["fedavg_test_auroc"], label="FedAvg MLP")
    ax[0].plot(np.arange(1, len(c["fedprox_test_auroc"]) + 1), c["fedprox_test_auroc"], label="FedProx MLP", alpha=0.8)
    ax[0].axhline(c["local_final_auroc"], color="grey", ls="--", label="Local MLPs (final)")
    ax[0].set_xlabel("Communication round"); ax[0].set_ylabel("Pooled test AUROC (%)")
    ax[0].set_title("(a) Pooled test AUROC across rounds"); ax[0].legend()
    sites = rep["sites"]
    for j, (m, name) in enumerate([("local", "Local MLP"), ("proposed", "Federated (proposed)")]):
        v = np.array([[r["detection_by_site"][m][i]["pattern_f1"] for i in range(len(sites))] for r in reps])
        ax[1].bar(np.arange(len(sites)) + (j - 0.5) * 0.38, v.mean(0), 0.38,
                  yerr=v.std(0, ddof=1) if len(reps) > 1 else None, capsize=3, label=name)
    ax[1].set_xticks(range(len(sites)), [LABEL[s] for s in sites], rotation=15)
    ax[1].set_ylabel("Pattern macro-F1 (%)"); ax[1].set_title("(b) Pattern macro-F1 by hospital")
    ax[1].set_ylim(0, 105); ax[1].legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_training_and_sites.png"), dpi=200); plt.close(fig)


def fig4(reps, out):
    if "loso" not in reps[0]:
        return
    sites = reps[0]["sites"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, k, t in ((ax[0], "auroc", "AUROC (%)"), (ax[1], "pattern_f1", "Pattern macro-F1 (%)")):
        for j, (w, name) in enumerate([("single_hospital", "Single partner hospital"), ("federated", "Federated (4 hospitals)"), ("own_local", "Own local model")]):
            v = np.array([[r["loso"][s][w][k] for s in sites] for r in reps])
            a.bar(np.arange(len(sites)) + (j - 1) * 0.27, v.mean(0), 0.27,
                  yerr=v.std(0, ddof=1) if len(reps) > 1 else None, capsize=2, label=name)
        a.set_xticks(range(len(sites)), [LABEL[s] for s in sites], rotation=15); a.set_ylabel(t)
    ax[0].set_ylim(85, 100); ax[0].legend(fontsize=8); ax[0].set_title("(a) Held-out hospital AUROC")
    ax[1].set_title("(b) Held-out hospital pattern F1")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_unseen_hospitals.png"), dpi=200); plt.close(fig)


def fig5(rep, out, top=14):
    e = rep["explain"]
    F = e["features"]; phi = np.array(e["phi"]); X = np.array(e["x_raw"])
    order = np.argsort(-np.abs(phi).mean(0))[:top]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for row, j in enumerate(order[::-1]):
        x = X[:, j]
        col = (x - np.percentile(x, 5)) / max(np.percentile(x, 95) - np.percentile(x, 5), 1e-9)
        sc = ax.scatter(phi[:, j], row + rng.normal(0, 0.09, len(x)), c=np.clip(col, 0, 1), cmap="coolwarm", s=7)
    ax.set_yticks(range(len(order)), [F[j] for j in order[::-1]])
    ax.axvline(0, color="grey", lw=0.8); ax.set_xlabel("Shapley value (impact on P(DILI))")
    cb = fig.colorbar(sc, ax=ax, ticks=[0, 1]); cb.ax.set_yticklabels(["Low", "High"]); cb.set_label("Feature value")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_shapley_summary.png"), dpi=200); plt.close(fig)


def fig6(reps, out, top=14):
    e0 = reps[0]["explain"]
    F = e0["features"]; sites = reps[0]["sites"]
    fed = np.mean([r["explain"]["federated_importance"] for r in reps], 0)
    order = np.argsort(-fed)[:top]
    M = np.array([np.mean([r["explain"]["site_importance"][s] for r in reps], 0) for s in sites])
    M = M / M.max(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].imshow(M[:, order], cmap="Blues", aspect="auto", vmin=0, vmax=1)
    for i in range(len(sites)):
        for j, jj in enumerate(order):
            ax[0].text(j, i, f"{M[i, jj]:.2f}", ha="center", va="center", fontsize=7, color="w" if M[i, jj] > 0.6 else "k")
    ax[0].set_xticks(range(len(order)), [F[j] for j in order], rotation=45, ha="right")
    ax[0].set_yticks(range(len(sites)), [LABEL[s] for s in sites])
    ax[0].set_title("(a) Locally computed feature importance (scaled to site maximum)")
    if "counterfactual_prescribing" in e0:
        acts = list(e0["counterfactual_prescribing"]["action_pct"].keys())
        pr = np.array([np.mean([r["explain"]["counterfactual_prescribing"]["action_pct"][a] for r in reps]) for a in acts])
        dt = np.array([np.mean([r["explain"]["counterfactual_detection"]["action_pct"][a] for r in reps]) for a in acts])
        o = np.argsort(pr)
        y = np.arange(len(acts))
        ax[1].barh(y + 0.2, pr[o], 0.4, color="#8e5ea2", label="Prescribing-time model (top 10% risk)")
        ax[1].barh(y - 0.2, dt[o], 0.4, color="#e07b39", label="Day-7 detection model (P ≥ 0.5)")
        ax[1].set_yticks(y, [acts[i] for i in o]); ax[1].legend(fontsize=7)
        ax[1].set_xlabel("Flagged patients whose counterfactual uses it (%)")
        ax[1].set_title("(b) Changes used in\nactionable counterfactuals")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_site_importance_counterfactuals.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results")
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.indir, "replicate_*.json")))]
    if not reps:
        sys.exit("no replicate_*.json files found")
    fig2(reps[0], a.outdir)
    fig3(reps, a.outdir)
    fig4(reps, a.outdir)
    if "explain" in reps[0]:
        fig5(reps[0], a.outdir)
        fig6(reps, a.outdir)
    print("figures written to", a.outdir)


if __name__ == "__main__":
    main()
